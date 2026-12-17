"""
Centralized configuration.

Why this file exists:
- Keep ALL env-based configuration in ONE place.
- Avoid os.getenv() scattered across the codebase.
- Provide typed defaults + safe parsing (int/float).

Fallback:
This ensures the app always has valid configuration, even if environment variables are missing.

Each embedding model must use its own Chroma collection. This prevents mixing vector spaces across models and ensures fair evaluation.
"""

import os
from pathlib import Path
from functools import lru_cache
from pydantic import BaseModel

# Default data directory: app/data (papers.json, BM25 payloads, local Chroma).
# docker-compose.yml mounts exactly this folder as a volume.
_DEFAULT_DATA_DIR = str(Path(__file__).resolve().parents[1] / "data")


class Settings(BaseModel):
    # Runtime mode
    ENV: str = "dev"

    # Local data directory (single place for all files the app writes)
    DATA_DIR: str = _DEFAULT_DATA_DIR

    # ChromaDB connection settings
    # CHROMA_HOST set   -> Chroma server (HttpClient), e.g. the docker-compose service
    # CHROMA_HOST empty -> embedded local Chroma (PersistentClient) under CHROMA_PATH
    CHROMA_HOST: str = "chromadb"
    CHROMA_PORT: int = 8000
    CHROMA_PATH: str = str(Path(_DEFAULT_DATA_DIR) / "chroma")
    CHROMA_COLLECTION: str = "xai_papers"

    # Embedding model configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Search defaults (used by the API schemas and the UI)
    TOP_K_DEFAULT: int = 5
    ALPHA_DEFAULT: float = 0.7

    # Logging (file-only)
    LOG_LEVEL: str = "INFO"
    LOG_FILE_PATH: str = "/app/logs/app.log"

    # RAG / LLM (any OpenAI-compatible Chat Completions API:
    # OpenAI, xAI, Groq, Ollama, vLLM, LM Studio, ...)
    LLM_BASE_URL: str = "https://api.openai.com/v1"
    LLM_API_KEY: str = ""          # may stay empty for local servers (e.g. Ollama)
    LLM_MODEL: str = ""            # empty = RAG disabled (/ask returns 503)
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 700
    LLM_TIMEOUT_S: int = 120

    # RAG retrieval defaults (used by the API schemas and the UI)
    RAG_TOP_K: int = 5             # number of distinct papers given to the LLM
    RAG_ALPHA: float = 0.7         # same meaning as in /search
    RAG_MIN_COSINE: float = 0.3    # drop sources whose raw cosine similarity is lower


def _read_env(key: str, default: str | None = None) -> str | None:
    val = os.getenv(key)
    if val is None:
        return default
    val = val.strip()
    return val if val else default


def _read_int(key: str, default: int) -> int:
    raw = _read_env(key, None)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_float(key: str, default: float) -> float:
    raw = _read_env(key, None)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = _read_env("DATA_DIR", _DEFAULT_DATA_DIR)

    return Settings(
        ENV=_read_env("ENV", "dev"),

        DATA_DIR=data_dir,

        # Read raw on purpose: an explicitly EMPTY value selects embedded local Chroma.
        CHROMA_HOST=(os.getenv("CHROMA_HOST", "chromadb") or "").strip(),
        CHROMA_PORT=_read_int("CHROMA_PORT", 8000),
        CHROMA_PATH=_read_env("CHROMA_PATH", str(Path(data_dir) / "chroma")),

        CHROMA_COLLECTION=_read_env("CHROMA_COLLECTION", "xai_papers"),
        EMBEDDING_MODEL=_read_env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),

        TOP_K_DEFAULT=_read_int("TOP_K_DEFAULT", 5),
        ALPHA_DEFAULT=_read_float("ALPHA_DEFAULT", 0.7),

        LOG_LEVEL=_read_env("LOG_LEVEL", "INFO"),
        LOG_FILE_PATH=_read_env("LOG_FILE_PATH", "/app/logs/app.log"),

        LLM_BASE_URL=_read_env("LLM_BASE_URL", "https://api.openai.com/v1"),
        LLM_API_KEY=_read_env("LLM_API_KEY", ""),
        LLM_MODEL=_read_env("LLM_MODEL", ""),
        LLM_TEMPERATURE=_read_float("LLM_TEMPERATURE", 0.1),
        LLM_MAX_TOKENS=_read_int("LLM_MAX_TOKENS", 700),
        LLM_TIMEOUT_S=_read_int("LLM_TIMEOUT_S", 120),

        RAG_TOP_K=_read_int("RAG_TOP_K", 5),
        RAG_ALPHA=_read_float("RAG_ALPHA", 0.7),
        RAG_MIN_COSINE=_read_float("RAG_MIN_COSINE", 0.3),
    )


settings = get_settings()
