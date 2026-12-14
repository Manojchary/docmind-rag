import math
import re
from collections import Counter, defaultdict


def terms(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_search(query: str, documents: list[dict], limit: int = 10) -> list[dict]:
    if not documents:
        return []
    tokenized = [terms(d["text"]) for d in documents]
    avg_len = sum(map(len, tokenized)) / len(tokenized) or 1
    df = Counter(t for doc in tokenized for t in set(doc))
    qterms = set(terms(query))
    scores = []
    for i, doc_terms in enumerate(tokenized):
        counts = Counter(doc_terms)
        score = 0.0
        for term in qterms:
            freq = counts[term]
            if freq:
                idf = math.log(1 + (len(documents) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * len(doc_terms) / avg_len))
        scores.append((score, i))
    scores.sort(key=lambda item: item[0], reverse=True)
    return [documents[i] for score, i in scores[:limit] if score > 0]


def cosine_search(query_vector: list[float], documents: list[dict], vectors: dict[str, list[float]], limit: int = 10) -> list[dict]:
    def cosine(a, b):
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
        return dot / norm if norm else 0.0
    scored = [(cosine(query_vector, vectors[d["chunk_id"]]), d) for d in documents if d["chunk_id"] in vectors]
    return [d for score, d in sorted(scored, key=lambda x: x[0], reverse=True)[:limit] if score > 0]


def reciprocal_rank_fusion(*rankings: list[dict], k: int = 60, limit: int = 10) -> list[dict]:
    scores = defaultdict(float)
    docs = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            key = doc["chunk_id"]
            docs[key] = doc
            scores[key] += 1 / (k + rank)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)[:limit]]


def has_sufficient_context(query: str, docs: list[dict]) -> bool:
    q = set(terms(query)) - {"what", "when", "where", "who", "how", "does", "the", "is", "are", "can", "a", "an", "to", "of", "for", "in"}
    corpus = set(terms(" ".join(d["text"] for d in docs)))
    return bool(docs) and bool(q & corpus)
