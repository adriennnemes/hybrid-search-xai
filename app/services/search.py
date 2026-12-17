"""
Hybrid search.

We combine:
- semantic similarity from ChromaDB (cosine space)
- lexical BM25 score

Steps:
1) Candidate pool = top semantic hits UNION top BM25 hits
2) Every candidate gets BOTH raw scores:
   - BM25 score from the full BM25 score vector
   - cosine similarity from its stored embedding (for BM25-only candidates)
   So no candidate gets an artificial 0 just because it was found by one method only.
3) Normalize both to [0, 1] over the pool (min-max) and mix with alpha:
     final = alpha * semantic + (1 - alpha) * lexical
4) Rank chunks, then group them per paper (one result per paper).

This keeps the ranking logic transparent.
"""

from typing import List, Dict, Any, Tuple
from .embeddings import embed_texts
from .indexing import get_collection, get_bm25_index, tokenize_for_bm25
import numpy as np
import logging

logger = logging.getLogger(__name__)


def _normalize(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    mn = float(scores.min())
    mx = float(scores.max())
    if mx - mn < 1e-9:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - mn) / (mx - mn)).astype(np.float32)


# -------------------- Semantic retrieval --------------------

def _query_embedding(query: str) -> np.ndarray:
    return embed_texts([query])[0]


def semantic_search(query: str, top_k: int = 10, q_emb: np.ndarray | None = None) -> List[Dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        return []

    logger.info("Semantic search: top_k=%d, query='%s'", top_k, query[:60])

    collection = get_collection()
    if q_emb is None:
        q_emb = _query_embedding(query)

    res = collection.query(
        query_embeddings=[q_emb.tolist()],
        n_results=int(top_k),
        include=["documents", "metadatas", "distances"],
    )

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    out: List[Dict[str, Any]] = []
    for i in range(len(ids)):
        dist = float(dists[i]) if dists else 0.0
        sim = 1.0 - dist  # cosine space: distance ~ 1 - cosine_similarity
        out.append(
            {
                "id": ids[i],
                "document": docs[i],
                "metadata": metas[i],
                "score_semantic_raw": sim,
            }
        )
    return out


def _cosine_for_ids(ids: List[str], q_emb: np.ndarray) -> Dict[str, float]:
    """
    Exact cosine similarity for specific chunk IDs, using their stored embeddings.
    Embeddings are normalized, so cosine = dot product.
    """
    if not ids:
        return {}

    res = get_collection().get(ids=ids, include=["embeddings"])
    got_ids = res.get("ids") or []
    embs = res.get("embeddings")
    if embs is None or len(got_ids) == 0:
        return {}

    sims = np.asarray(embs, dtype=np.float32) @ q_emb.astype(np.float32)
    return {cid: float(s) for cid, s in zip(got_ids, sims)}


# -------------------- Lexical retrieval --------------------

def _bm25_scores(query: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    BM25 scores for ALL chunks (aligned with payload["ids"]) + the payload.
    """
    bm25, payload = get_bm25_index()
    q_tokens = tokenize_for_bm25(query)

    if bm25 is None or not q_tokens:
        return np.zeros(len(payload.get("ids") or []), dtype=np.float32), payload

    return np.array(bm25.get_scores(q_tokens), dtype=np.float32), payload


def lexical_search_bm25(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        return []

    logger.info("Lexical BM25 search: top_k=%d, query='%s'", top_k, query[:60])

    scores, payload = _bm25_scores(query)
    if scores.size == 0:
        return []

    ids = payload["ids"]
    metas = payload["metas"]
    docs = payload["docs"]

    k = max(1, min(int(top_k), scores.size))
    idx = np.argsort(scores)[::-1][:k]

    out: List[Dict[str, Any]] = []
    for i in idx:
        if scores[i] <= 0:
            continue
        out.append(
            {
                "id": ids[i],
                "document": docs[i],
                "metadata": metas[i],
                "score_lexical_raw": float(scores[i]),
            }
        )
    return out


# -------------------- Hybrid retrieval (chunk level) --------------------

def hybrid_retrieve(query: str, top_k: int = 5, alpha: float = 0.7) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval core (chunk level).

    top_k = number of results the caller needs; it sizes the candidate pool.
    Returns the WHOLE fused candidate pool ranked by score (desc), so callers
    can group chunks per paper and still fill top_k papers.

    Each item keeps the FULL chunk text ("document"), metadata and all score
    components (raw + normalized).
    """
    query = (query or "").strip()
    if not query:
        return []

    alpha = max(0.0, min(1.0, float(alpha)))

    logger.info("Hybrid search: top_k=%d, alpha=%.2f, query='%s'", top_k, alpha, query[:60])

    q_emb = _query_embedding(query)

    sem = semantic_search(query, top_k=max(20, top_k * 5), q_emb=q_emb)
    lex = lexical_search_bm25(query, top_k=max(50, top_k * 10))

    logger.info("Candidates: semantic=%d, lexical=%d", len(sem), len(lex))

    # 1) Candidate pool (union)
    merged: Dict[str, Dict[str, Any]] = {}

    for r in sem:
        rid = r["id"]
        merged.setdefault(rid, {"id": rid, "metadata": r["metadata"], "document": r["document"]})
        merged[rid]["semantic_raw"] = r.get("score_semantic_raw", 0.0)
        merged[rid]["found_by_semantic"] = True

    for r in lex:
        rid = r["id"]
        merged.setdefault(rid, {"id": rid, "metadata": r["metadata"], "document": r["document"]})
        merged[rid]["found_by_lexical"] = True

    if not merged:
        return []

    ids = list(merged.keys())

    # 2) Complete the scores: every candidate gets both raw scores
    bm25_all, payload = _bm25_scores(query)
    bm25_pos = {cid: i for i, cid in enumerate(payload.get("ids") or [])}
    for rid in ids:
        pos = bm25_pos.get(rid)
        merged[rid]["lexical_raw"] = float(bm25_all[pos]) if pos is not None else 0.0

    missing_sem = [rid for rid in ids if "semantic_raw" not in merged[rid]]
    cos = _cosine_for_ids(missing_sem, q_emb)
    for rid in missing_sem:
        merged[rid]["semantic_raw"] = cos.get(rid, 0.0)

    sem_raw = np.array([merged[i]["semantic_raw"] for i in ids], dtype=np.float32)
    lex_raw = np.array([merged[i]["lexical_raw"] for i in ids], dtype=np.float32)

    # --- Debug: pool + overlap + raw score stats ---
    sem_only = sum(1 for i in ids if merged[i].get("found_by_semantic") and not merged[i].get("found_by_lexical"))
    lex_only = sum(1 for i in ids if merged[i].get("found_by_lexical") and not merged[i].get("found_by_semantic"))
    both = len(ids) - sem_only - lex_only

    logger.info(
        "POOL DEBUG | merged=%d | both=%d | sem_only=%d | lex_only=%d",
        len(ids), both, sem_only, lex_only
    )

    logger.info(
        "RAW DEBUG  | sem_raw[min=%.4f max=%.4f] | lex_raw[min=%.4f max=%.4f]",
        float(sem_raw.min()), float(sem_raw.max()),
        float(lex_raw.min()), float(lex_raw.max()),
    )
    # --- End debug ---

    # 3) Normalize + fuse
    sem_n = _normalize(sem_raw)
    lex_n = _normalize(lex_raw)

    scored: List[Dict[str, Any]] = []
    for idx, rid in enumerate(ids):
        item = merged[rid]
        item["score"] = alpha * float(sem_n[idx]) + (1.0 - alpha) * float(lex_n[idx])
        item["semantic_norm"] = float(sem_n[idx])
        item["lexical_norm"] = float(lex_n[idx])
        scored.append(item)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored


# -------------------- Paper-level grouping --------------------

def _paper_key(meta: Dict[str, Any]) -> str:
    return meta.get("arxiv_id") or meta.get("abs_url") or meta.get("title") or ""


def group_by_paper(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group ranked chunks into papers (input must be sorted by score, desc).

    Returns one entry per paper, in rank order of its best chunk:
      {"metadata": ..., "best": <best chunk>, "chunks": [<chunks in document order>]}
    """
    papers: Dict[str, Dict[str, Any]] = {}

    for c in chunks:
        meta = c.get("metadata") or {}
        key = _paper_key(meta)
        if not key:
            continue
        if key not in papers:
            papers[key] = {"metadata": meta, "best": c, "chunks": []}
        papers[key]["chunks"].append(c)

    for p in papers.values():
        p["chunks"].sort(key=lambda c: (c.get("metadata") or {}).get("chunk_index", 0))

    return list(papers.values())  # dict keeps insertion order -> ranked


# -------------------- Public search API --------------------

def hybrid_search(query: str, top_k: int = 5, alpha: float = 0.7) -> List[Dict[str, Any]]:
    """
    Hybrid search for the /search API: one result per paper.

    Each paper is represented by its best-scoring chunk (text, score, explain).
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    papers = group_by_paper(hybrid_retrieve(query, top_k=top_k, alpha=alpha))[: int(top_k)]

    out: List[Dict[str, Any]] = []
    for p in papers:
        r = p["best"]
        m = r.get("metadata") or {}  # metadata of the best chunk
        doc = (r.get("document") or "").strip()

        out.append(
            {
                "title": m.get("title", ""),
                "summary": doc[:800] + ("…" if len(doc) > 800 else ""),
                "authors": [a.strip() for a in (m.get("authors") or "").split(",") if a.strip()],
                "published": m.get("published", ""),
                "updated": m.get("updated", ""),
                "abs_url": m.get("abs_url", ""),
                "pdf_url": m.get("pdf_url", ""),
                "score": float(r["score"]),
                "explain": {
                    "alpha": alpha,
                    "semantic_component": float(r["semantic_norm"]),
                    "lexical_component": float(r["lexical_norm"]),
                    "semantic_raw_cosine": r.get("semantic_raw"),
                    "lexical_raw_bm25": r.get("lexical_raw"),
                    "semantic_metric": "cosine (via Chroma distance)",
                    "lexical_metric": "BM25",
                    "chunk_index": m.get("chunk_index"),
                    "token_span": [m.get("start_token"), m.get("end_token")],
                },
            }
        )

    logger.info("Returning %d results", len(out))
    return out
