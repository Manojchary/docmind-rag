import re
from app.search import bm25_search, cosine_search, reciprocal_rank_fusion, has_sufficient_context


def parse_citations(answer: str, documents: list[dict]) -> tuple[str, list[dict]]:
    by_id = {d["chunk_id"]: d for d in documents}
    found = []
    seen = set()
    for chunk_id in re.findall(r"\[([a-zA-Z0-9_-]+)\]", answer):
        doc = by_id.get(chunk_id)
        if doc and chunk_id not in seen:
            found.append({"source": doc["source"], "page": doc["page"], "chunk_id": chunk_id, "snippet": doc["text"][:240]})
            seen.add(chunk_id)
    cleaned = re.sub(r"\[([a-zA-Z0-9_-]+)\]", "", answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return cleaned, found


def run_rag(question: str, docs: list[dict], vectors: dict, client, top_k: int = 5, query_vector: list[float] | None = None) -> dict:
    if query_vector is None:
        query_vector = client.embed([question], task_type="RETRIEVAL_QUERY")[0] if vectors else []
    keyword = bm25_search(question, docs, top_k * 3)
    semantic = cosine_search(query_vector, docs, vectors, top_k * 3) if query_vector else []
    retrieved = reciprocal_rank_fusion(keyword, semantic, limit=top_k)
    if not has_sufficient_context(question, retrieved):
        return {"answer": "I could not find enough information in the available documents to answer that question.", "citations": [], "confidence": 0.0}
    context = "\n\n".join(f"[{d['chunk_id']}] Source: {d['source']}, page {d['page']}\n{d['text']}" for d in retrieved)
    prompt = ("Answer the question using only the context below. If it does not contain the answer, say you do not know. "
              "For answers with multiple topics, use Markdown bullets with short bold labels. Return plain Markdown, "
              "without wrapping the whole answer in quotes or escaping Markdown characters. Cite each factual claim "
              "with its exact chunk ID in square brackets. Do not invent citations.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    raw = client.answer(prompt)
    answer, citations = parse_citations(raw, retrieved)
    return {"answer": answer, "citations": citations, "confidence": min(1.0, len(citations) / max(1, len(retrieved)))}
