"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the Enterprise Hybrid RAG assistant."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    LLM_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.groq.com/openai/v1"
    LLM_MODEL: str = "openai/gpt-oss-120b"

    DENSE_MODEL: str = "BAAI/bge-small-en-v1.5"
    SPARSE_MODEL: str = "Qdrant/bm25"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    QDRANT_PATH: str = ":memory:"

    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120

    @model_validator(mode="after")
    def _fallback_groq_api_key(self) -> "Settings":
        """Use GROQ_API_KEY when LLM_API_KEY is unset or left as the example placeholder."""
        if self.LLM_API_KEY in ("", "your_groq_api_key_here") and self.GROQ_API_KEY:
            self.LLM_API_KEY = self.GROQ_API_KEY
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()
