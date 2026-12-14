import json
import logging
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


class GeminiClient:
    def __init__(self, api_key: str, chat_model: str, embedding_model: str, timeout: int = 25):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not configured")
        self.api_key = api_key
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def embed(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        vectors = []
        for offset in range(0, len(texts), 100):
            batch = texts[offset:offset + 100]
            requests = [{
                "model": f"models/{self.embedding_model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
            } for text in batch]
            result = self._post(self.embedding_model, "batchEmbedContents", {"requests": requests})
            vectors.extend(item["values"] for item in result.get("embeddings", []))
            if len(vectors) != offset + len(batch):
                raise LLMError("Gemini returned an incomplete embedding response")
        return vectors

    def answer(self, prompt: str) -> str:
        result = self._post(self.chat_model, "generateContent", {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0},
        })
        candidates = result.get("candidates", [])
        if not candidates:
            raise LLMError("Gemini returned no answer")
        parts = candidates[0].get("content", {}).get("parts", [])
        answer = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
        if not answer:
            raise LLMError("Gemini returned an empty answer")
        return answer

    def _post(self, model: str, method: str, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.base_url}/{model}:{method}",
            data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except HTTPError as exc:
                retryable = exc.code in {408, 429, 500, 502, 503, 504}
                if not retryable or attempt == 2:
                    logger.warning("Gemini request failed", extra={"status_code": exc.code})
                    if exc.code == 429:
                        raise LLMError("Gemini API quota or rate limit was exceeded") from exc
                    raise LLMError("Gemini rejected the request or is temporarily unavailable") from exc
            except (URLError, TimeoutError):
                if attempt == 2:
                    logger.warning("Gemini request timed out or could not connect")
                    raise LLMError("Gemini is temporarily unavailable")
            time.sleep(0.4 * (2 ** attempt))
