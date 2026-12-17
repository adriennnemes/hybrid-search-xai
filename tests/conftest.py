"""
Test setup.

- Runs fully offline: a tiny deterministic "embedding model" replaces
  SentenceTransformer, so no model download is needed.
- Uses an embedded Chroma (CHROMA_HOST empty) and a temporary DATA_DIR.

The environment must be set BEFORE app modules are imported,
because app/core/config.py reads it at import time.
"""

import os
import re
import hashlib
import tempfile

_TMP = tempfile.mkdtemp(prefix="hybrid_search_tests_")
os.environ["DATA_DIR"] = _TMP
os.environ["CHROMA_HOST"] = ""
os.environ["CHROMA_PATH"] = os.path.join(_TMP, "chroma")
os.environ["CHROMA_COLLECTION"] = "test_papers"
os.environ["LOG_FILE_PATH"] = os.path.join(_TMP, "app.log")

import numpy as np
import pytest


class FakeTokenizer:
    """
    Whitespace tokenizer with a growing vocabulary.

    Like a real HF "fast" tokenizer it returns character offsets, and like an
    uncased model its decode() lowercases, so tests can tell the two paths apart.
    """

    is_fast = True

    def __init__(self):
        self.vocab, self.inv = {}, {}

    def _id(self, w):
        if w not in self.vocab:
            self.vocab[w] = len(self.vocab)
            self.inv[self.vocab[w]] = w
        return self.vocab[w]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        matches = list(re.finditer(r"\S+", text))
        out = {"input_ids": [self._id(m.group()) for m in matches]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in matches]
        return out

    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids).lower()


class FakeEmbedder:
    """Bag-of-words hashing embedder (normalized), deterministic."""

    dim = 128
    max_seq_length = 64

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            out[r] /= np.linalg.norm(out[r]) or 1.0
        return out


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    from app.services import embeddings

    emb = FakeEmbedder()
    monkeypatch.setattr(embeddings, "_get_embedder", lambda: emb)
    monkeypatch.setattr(embeddings, "_get_tokenizer", lambda: emb.tokenizer)
    return emb


def make_paper(i: int, summary: str) -> dict:
    return {
        "arxiv_id": f"0000.{i:05d}v1",
        "title": f"Paper {i}",
        "summary": summary,
        "authors": ["A. Author", "B. Author"],
        "published": "2024-01-01T00:00:00Z",
        "updated": "2024-01-01T00:00:00Z",
        "abs_url": f"https://arxiv.org/abs/0000.{i:05d}v1",
        "pdf_url": f"https://arxiv.org/pdf/0000.{i:05d}v1",
        "categories": ["cs.AI"],
        "source_query": "test",
        "source_scope": "all",
    }


SAMPLE_PAPERS = [
    make_paper(1, "Counterfactual explanations show how an input must change to flip the model decision. " * 4),
    make_paper(2, "Feature attribution methods such as SHAP and LIME assign importance to input features. " * 4),
    make_paper(3, "Post-hoc explanation methods explain a trained black-box model after training. " * 4),
    make_paper(4, "Human-centered explainable AI studies how users understand and trust explanations. " * 4),
    make_paper(5, "Model debugging uses explanations to find spurious correlations in the training data. " * 4),
]


@pytest.fixture
def indexed_papers():
    """Write sample papers and build both indexes (clean rebuild)."""
    from app.storage.db import save_papers
    from app.services.indexing import rebuild_all

    save_papers(SAMPLE_PAPERS)
    rebuild_all(max_tokens=24, overlap_tokens=4)
    return SAMPLE_PAPERS
