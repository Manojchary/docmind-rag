from app.ingest import split_text
from app.search import reciprocal_rank_fusion
from app.rag import parse_citations
from app.limits import RateLimiter
from app.cache import TTLCache
from app.llm import GeminiClient


def test_chunk_overlap_and_boundaries():
    chunks = split_text("alpha beta gamma delta epsilon", 12, 4)
    assert chunks == ["alpha beta", "beta gamma", "gamma delta", "delta epsilon"]


def test_rrf_combines_disagreeing_rankers():
    a, b, c = ({"chunk_id": x} for x in "abc")
    ranked = reciprocal_rank_fusion([a, b], [b, c], k=60)
    assert ranked[0]["chunk_id"] == "b"


def test_citation_parser_filters_unknown_ids():
    docs = [{"chunk_id": "known-1", "source": "policy.md", "page": 1, "text": "Relevant text"}]
    answer, citations = parse_citations("Yes [known-1] and [missing-2].", docs)
    assert answer == "Yes and."
    assert len(citations) == 1


def test_limiter_and_window_reset(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.limits.time.monotonic", lambda: clock[0])
    limiter = RateLimiter(1, 10)
    assert limiter.allow("127.0.0.1")
    assert not limiter.allow("127.0.0.1")
    clock[0] = 111.0
    assert limiter.allow("127.0.0.1")


def test_cache_normalization_and_version_change():
    cache = TTLCache(60)
    cache.set("  What is this? ", "v1", {"ok": True})
    assert cache.get("what   is THIS?", "v1") == {"ok": True}
    assert cache.get("what is this?", "v2") is None


def test_gemini_embeddings_and_answer_parsing():
    client = GeminiClient("secret", "gemini-3.5-flash-lite", "gemini-embedding-001")
    calls = []

    def fake_post(model, method, payload):
        calls.append((model, method, payload))
        if method == "batchEmbedContents":
            return {"embeddings": [{"values": [0.1, 0.2]} for _ in payload["requests"]]}
        return {"candidates": [{"content": {"parts": [{"text": "Grounded answer [c1]."}]}}]}

    client._post = fake_post
    assert client.embed(["first", "second"], task_type="RETRIEVAL_DOCUMENT") == [[0.1, 0.2], [0.1, 0.2]]
    assert client.answer("question") == "Grounded answer [c1]."
    assert calls[0][1] == "batchEmbedContents"
    assert calls[0][2]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert calls[1][1] == "generateContent"
