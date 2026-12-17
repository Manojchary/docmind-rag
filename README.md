# docmind-rag

Docmind is a small document question answering app. It indexes PDF, text, and Markdown files, retrieves matching passages, and asks a language model to answer with citations to the source file, page, and chunk.

Try the live app: [docmind-rag-ivory.vercel.app](https://docmind-rag-ivory.vercel.app).

## Architecture

```mermaid
flowchart LR
  U[React web app] -->|/api/ask| F[FastAPI]
  U -->|/api/upload| F
  F --> R[Hybrid retrieval]
  R --> B[BM25 keyword search]
  R --> V[Cosine embedding search]
  B --> X[RRF fusion]
  V --> X
  X --> L[Gemini answer model]
  L --> C[Citation parser]
  C --> U
  D[(Committed data/embeddings.json)] --> F
```

## Features

- Hybrid keyword and vector retrieval with reciprocal rank fusion.
- Answers grounded in retrieved chunks, with source/page citations.
- Explicit insufficient-context response, normalized-question cache, and per-client rate limiting.
- Upload PDF, TXT, and MD files up to 4 MB.
- Evaluation harness with retrieval hit rate, keyword coverage, and optional LLM faithfulness judging.

## Stack

Python 3.11, FastAPI, Pydantic v2, Gemini API, pypdf, Vite, React, and TypeScript. No persistent vector database is used.

## Local setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm install && cd ..
copy .env.example .env
uvicorn api.index:app --reload
```

In another terminal, run `cd frontend && npm run dev`. Vite proxies `/api` to the local FastAPI server. The backend loads `.env` for local use; deployment secrets belong in the Vercel project environment settings.

Set `GEMINI_API_KEY` in `.env` for local use. The app starts with an empty library: users upload their own documents. To prepare semantic search vectors for any files you intentionally place in `data/corpus`, run `python scripts/build_embeddings.py`. New uploads receive embeddings immediately and are held in the current server process; serverless instances do not share uploaded files or runtime memory.

## Environment variables

| Name | Purpose | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini API authentication | unset |
| `LLM_PROVIDER` | Provider selection | `gemini` |
| `GEMINI_CHAT_MODEL` | Answer model | `gemini-3.5-flash-lite` |
| `GEMINI_EMBEDDING_MODEL` | Embedding model | `gemini-embedding-001` |
| `DATA_DIR` | Data directory | `data` |
| `CHUNK_SIZE` | Chunk character target | `900` |
| `CHUNK_OVERLAP` | Chunk overlap in characters | `120` |
| `TOP_K` | Retrieved context count | `5` |
| `RATE_LIMIT` | Requests per client per window | `30` |
| `RATE_WINDOW_SECONDS` | Rate limit window | `60` |
| `CACHE_TTL_SECONDS` | In-memory cache lifetime | `180` |

## API examples

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/ask -H "Content-Type: application/json" -d '{"question":"How many vacation days do employees receive?"}'
curl -X POST http://localhost:8000/api/upload -F "file=@handbook.pdf"
```

## Tests and evaluation

Run tests with `pytest`. Run the evaluation harness with `python -m app.evaluate`; its computed output is written to `eval/results.json` and `eval/report.md`. Use `python -m app.evaluate --dry-run` to skip model calls and calculate retrieval results from BM25 only. Evaluation numbers come from running `python -m app.evaluate`; see [eval/report.md](eval/report.md).

## Design decisions

### Hybrid retrieval

BM25 handles exact names, identifiers, and policy terms well. Embedding cosine search can find semantically related language. Using both makes retrieval useful across different phrasing.

### Reciprocal rank fusion

BM25 scores and cosine scores are on different scales. RRF combines rank positions without requiring score calibration.

### In-memory serverless index

Vercel functions cannot provide shared persistent disk. The committed embeddings file is empty by default; uploaded material is process-local and may disappear when an instance is recycled. A shared external vector store and object storage are appropriate next steps for multi-instance persistence.

### Limitations and next steps

Uploads are not durable across serverless instances. The in-memory limiter and cache are also per process. The insufficient-context check is a lightweight lexical guard, and the faithfulness judge requires an LLM call. Next steps include durable object storage, a shared cache and limiter, authentication and tenant isolation, richer PDF extraction, and a production-grade evaluation review.

## Deploy to Vercel

Import the repository into Vercel, set `GEMINI_API_KEY` as a protected production environment variable in Project Settings, then deploy. The Vite build is served from `frontend/dist`, and FastAPI handles the `/api/*` routes.
