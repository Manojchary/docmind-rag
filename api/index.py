import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from app.config import settings
from app.llm import LLMError, GeminiClient
from app.ingest import make_chunks
from app.rag import run_rag
from app.cache import TTLCache
from app.limits import RateLimiter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / settings.data_dir
CORPUS = DATA / "corpus"
EMBEDDINGS = DATA / "embeddings.json"
class JsonFormatter(logging.Formatter):
    def format(self, record):
        item = {"time": self.formatTime(record), "level": record.levelname, "message": record.getMessage()}
        for key in ("request_id", "latency_ms", "error"):
            if hasattr(record, key):
                item[key] = getattr(record, key)
        return json.dumps(item)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
logger = logging.getLogger("docmind")
app = FastAPI(title="docmind-rag")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
cache = TTLCache(settings.cache_ttl_seconds)
limiter = RateLimiter(settings.rate_limit, settings.rate_window_seconds)
documents: list[dict] = []
vectors: dict[str, list[float]] = {}
corpus_version = "empty"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def load_index():
    global documents, vectors, corpus_version
    if EMBEDDINGS.exists():
        data = json.loads(EMBEDDINGS.read_text(encoding="utf-8"))
        documents = [{k: v for k, v in item.items() if k != "embedding"} for item in data]
        vectors = {item["chunk_id"]: item["embedding"] for item in data if "embedding" in item}
    else:
        documents = []
        vectors = {}
    corpus_version = hashlib.sha256("".join(sorted(d["chunk_id"] for d in documents)).encode()).hexdigest()[:16]


load_index()


def get_client():
    if settings.llm_provider != "gemini":
        raise LLMError("Only the Gemini provider is configured")
    return GeminiClient(settings.gemini_api_key, settings.chat_model, settings.embedding_model)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    logger.info("request", extra={"request_id": request_id, "latency_ms": round((time.perf_counter() - started) * 1000, 2)})
    return response


@app.exception_handler(LLMError)
async def llm_error_handler(request, exc):
    return __import__("fastapi").responses.JSONResponse(status_code=503, content={"message": str(exc), "retry_after": 5})


@app.exception_handler(HTTPException)
async def http_error_handler(request, exc):
    from fastapi.responses import JSONResponse
    detail = exc.detail
    body = detail if isinstance(detail, dict) and "message" in detail else {"message": str(detail)}
    return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=422, content={"message": "Invalid request"})


@app.exception_handler(Exception)
async def internal_error_handler(request, exc):
    from fastapi.responses import JSONResponse
    logger.error("request failed", extra={"error": type(exc).__name__})
    return JSONResponse(status_code=500, content={"message": "Internal server error"})


@app.get("/api/health")
def health():
    return {"status": "ok", "version": corpus_version}


@app.get("/api/documents")
def list_documents():
    grouped = {}
    for doc in documents:
        grouped[doc["source"]] = grouped.get(doc["source"], 0) + 1
    return [{"source": name, "chunk_count": count} for name, count in sorted(grouped.items())]


@app.post("/api/ask")
def ask(payload: AskRequest, request: Request):
    global documents
    started = time.perf_counter()
    if not limiter.allow(request.client.host if request.client else "unknown", request.headers.get("x-api-key", "")):
        raise HTTPException(status_code=429, detail={"message": "Rate limit exceeded"})
    cached = cache.get(payload.question, corpus_version)
    if cached is not None:
        return {**cached, "cached": True, "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
    if not documents:
        return {"answer": "Upload a document to start asking questions.", "citations": [], "confidence": 0.0, "cached": False, "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
    client = get_client()
    result = run_rag(payload.question, documents, vectors, client, settings.top_k)
    response = {**result, "cached": False, "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
    cache.set(payload.question, corpus_version, response)
    return response


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    global documents, vectors, corpus_version
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, {"message": "Only PDF, TXT and MD files are supported"})
    content = await file.read(4 * 1024 * 1024 + 1)
    if len(content) > 4 * 1024 * 1024:
        raise HTTPException(413, {"message": "File exceeds 4 MB"})
    safe_name = Path(file.filename or "upload").name
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
        temp.write(content)
        temp.flush()
        added = make_chunks(Path(temp.name), settings.chunk_size, settings.chunk_overlap)
    for index, item in enumerate(added):
        item["source"] = safe_name
        item["chunk_id"] = hashlib.sha1(f"{safe_name}:{item['page']}:{index}:{item['text']}".encode()).hexdigest()[:12]
    client = get_client()
    new_vectors = client.embed([d["text"] for d in added]) if added else []
    for doc, vector in zip(added, new_vectors):
        vectors[doc["chunk_id"]] = vector
    documents = [d for d in documents if d["source"] != safe_name] + added
    corpus_version = hashlib.sha256("".join(sorted(d["chunk_id"] for d in documents)).encode()).hexdigest()[:16]
    return {"source": safe_name, "chunk_count": len(added), "version": corpus_version}


app.mount("/", StaticFiles(directory=str(ROOT / "frontend" / "dist"), html=True, check_dir=False), name="frontend")
