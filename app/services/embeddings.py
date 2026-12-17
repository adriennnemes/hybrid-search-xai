"""
Embeddings + token-based chunking.

This module does two jobs:
1) Create embeddings with SentenceTransformer
2) Split long texts into token chunks (better retrieval quality)

Model switching:
- Controlled via Settings (ENV / .env -> app/core/config.py)
- Env var: EMBEDDING_MODEL

- If you change the embedding model, you MUST rebuild indexes:
  POST /reset_all
  POST /reindex

Reason:
- Chroma stores vectors created by the embedding model.
  Mixing vectors from different models in the same collection is invalid.

Loading:
- The model is loaded lazily on first use and then kept in memory (one instance).
  Importing this module is cheap (no model download / load at import time).
"""

import logging
import numpy as np
from functools import lru_cache
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from app.core.config import settings

logger = logging.getLogger(__name__)

# Single source of truth for the default is config.py
MODEL_NAME = settings.EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    embedder = SentenceTransformer(MODEL_NAME)
    logger.info("Loaded embedding model: %s", MODEL_NAME)
    return embedder


@lru_cache(maxsize=1)
def _get_tokenizer():
    """
    SentenceTransformer usually provides a tokenizer.
    Only if it does not, we load the standard HF tokenizer.
    """
    tokenizer = getattr(_get_embedder(), "tokenizer", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return tokenizer


def get_embedding_model_name() -> str:
    """
    Return the model name configured for the backend.

    Useful for debugging and for UI / notebooks.
    """
    return MODEL_NAME


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Create normalized embeddings for a list of texts.

    Why normalize?
    - With normalized vectors, cosine similarity = dot product.
    - This matches typical Chroma cosine configurations.

    Returns:
    - shape: (N, dim)
    - dtype: float32
    """
    embedder = _get_embedder()

    if not texts:
        dim = embedder.get_sentence_embedding_dimension()
        return np.zeros((0, dim), dtype=np.float32)

    vecs = embedder.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return vecs.astype(np.float32)


def chunk_text(text: str, max_tokens: int = 224, overlap_tokens: int = 32) -> List[Dict]:
    """
    Token-based chunking with overlap.

    Why overlap?
    - If we cut in the middle of an important sentence,
      overlap keeps context for the next chunk.

    Chunk text:
    - Token boundaries come from the model tokenizer, but the chunk text is cut
      from the ORIGINAL text (via character offsets). Decoding token IDs would
      lowercase it (uncased models) and split punctuation ("post-hoc" ->
      "post - hoc"), which breaks BM25 matching, display and RAG context.
    - Fallback for tokenizers without offset support: decode the token IDs.

    Output format: list of dicts with metadata (index + token range)
    """
    text = (text or "").strip()
    if not text:
        return []

    if max_tokens <= 0:
        raise ValueError("max_tokens must be > 0")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be >= 0")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")

    # Ensure chunk size doesn't exceed embedding model max sequence length
    model_limit = getattr(_get_embedder(), "max_seq_length", None)
    if isinstance(model_limit, int) and model_limit > 0:
        max_tokens = min(max_tokens, model_limit - 2)
        # Keep the overlap valid after capping
        overlap_tokens = min(overlap_tokens, max_tokens - 1)

    tokenizer = _get_tokenizer()

    # Fast (Rust) tokenizers return character offsets for every token
    offsets = None
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
    else:
        token_ids = tokenizer.encode(text, add_special_tokens=False)

    chunks: List[Dict] = []
    start = 0
    idx = 0

    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        if offsets is not None:
            chunk_str = text[offsets[start][0] : offsets[end - 1][1]].strip()
        else:
            chunk_str = tokenizer.decode(token_ids[start:end]).strip()

        chunks.append(
            {
                "chunk_text": chunk_str,
                "chunk_index": idx,
                "start_token": start,
                "end_token": end,
            }
        )

        idx += 1
        if end == len(token_ids):
            break

        start = end - overlap_tokens

    return chunks
