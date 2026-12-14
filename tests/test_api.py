import io
import json
from fastapi.testclient import TestClient
import api.index as api


def test_health_and_ask(monkeypatch):
    monkeypatch.setattr(api, "documents", [{"chunk_id": "c1", "source": "a.md", "page": 1, "text": "The policy allows remote work."}])
    monkeypatch.setattr(api, "vectors", {})
    class Fake:
        def answer(self, prompt): return "Remote work is allowed [c1]."
        def embed(self, texts): return []
    monkeypatch.setattr(api, "get_client", lambda: Fake())
    client = TestClient(api.app)
    assert client.get("/api/health").json()["status"] == "ok"
    response = client.post("/api/ask", json={"question": "What is the remote work policy?"})
    assert response.status_code == 200
    assert response.json()["citations"][0]["chunk_id"] == "c1"


def test_empty_library_prompts_upload_without_model(monkeypatch):
    monkeypatch.setattr(api, "documents", [])
    monkeypatch.setattr(api, "vectors", {})
    monkeypatch.setattr(api, "get_client", lambda: (_ for _ in ()).throw(AssertionError("model should not be called")))
    response = TestClient(api.app).post("/api/ask", json={"question": "What is in my files?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Upload a document to start asking questions."
    assert response.json()["citations"] == []


def test_upload_size_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "CORPUS", tmp_path)
    client = TestClient(api.app)
    response = client.post("/api/upload", files={"file": ("large.txt", io.BytesIO(b"x" * (4 * 1024 * 1024 + 1)), "text/plain")})
    assert response.status_code == 413
