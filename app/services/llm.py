"""
Minimal LLM client for the RAG layer.

Why this design:
- Provider-agnostic: speaks the OpenAI-compatible Chat Completions API,
  which is supported by OpenAI, xAI (Grok), Groq, Ollama, vLLM, LM Studio, ...
- Switching provider = changing env vars only (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
- No extra dependency: uses `requests`, which the project already uses.

Configuration lives in app/core/config.py (Settings), like everything else.
"""

from typing import List, Dict
from ..core.config import settings
import requests
import logging

logger = logging.getLogger(__name__)


class LLMNotConfiguredError(RuntimeError):
    """Raised when RAG is called but no LLM model is configured."""


class LLMRequestError(RuntimeError):
    """Raised when the LLM provider fails or returns an unexpected response."""


def is_llm_configured() -> bool:
    return bool((settings.LLM_MODEL or "").strip() and (settings.LLM_BASE_URL or "").strip())


def get_llm_model_name() -> str:
    return settings.LLM_MODEL


def chat_completion(messages: List[Dict[str, str]]) -> str:
    """
    Send a chat request and return the assistant's text.

    messages: [{"role": "system" | "user" | "assistant", "content": "..."}]
    """
    if not is_llm_configured():
        raise LLMNotConfiguredError(
            "No LLM configured. Set LLM_MODEL (and LLM_BASE_URL / LLM_API_KEY) in .env."
        )

    url = settings.LLM_BASE_URL.rstrip("/") + "/chat/completions"

    headers = {"Content-Type": "application/json"}
    if settings.LLM_API_KEY:
        headers["Authorization"] = f"Bearer {settings.LLM_API_KEY}"

    payload = {
        "model": settings.LLM_MODEL,
        "messages": messages,
        "temperature": settings.LLM_TEMPERATURE,
        "max_tokens": settings.LLM_MAX_TOKENS,
    }

    logger.info("LLM request: model=%s, url=%s", settings.LLM_MODEL, url)

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=settings.LLM_TIMEOUT_S)
    except requests.RequestException as e:
        raise LLMRequestError(f"LLM provider not reachable: {e}") from e

    if resp.status_code >= 400:
        # Keep provider error text short (never log the API key)
        raise LLMRequestError(f"LLM provider error {resp.status_code}: {resp.text[:300]}")

    try:
        content = resp.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise LLMRequestError(f"Unexpected LLM response format: {resp.text[:300]}") from e

    return (content or "").strip()
