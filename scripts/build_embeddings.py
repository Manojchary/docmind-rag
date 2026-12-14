import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings
from app.ingest import make_chunks
from app.llm import GeminiClient


def main():
    root = Path(__file__).resolve().parents[1]
    chunks = []
    corpus = root / "data/corpus"
    for path in sorted(corpus.iterdir()) if corpus.exists() else []:
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt", ".md"}:
            chunks.extend(make_chunks(path, settings.chunk_size, settings.chunk_overlap))
    client = GeminiClient(settings.gemini_api_key, settings.chat_model, settings.embedding_model)
    vectors = client.embed([item["text"] for item in chunks])
    output = [{**item, "embedding": vector} for item, vector in zip(chunks, vectors)]
    (root / "data/embeddings.json").write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(output)} embedded chunks")


if __name__ == "__main__":
    main()
