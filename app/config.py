import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    data_dir: str = os.getenv("DATA_DIR", "data")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "5"))
    rate_limit: int = int(os.getenv("RATE_LIMIT", "30"))
    rate_window_seconds: int = int(os.getenv("RATE_WINDOW_SECONDS", "60"))
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "180"))


settings = Settings()
