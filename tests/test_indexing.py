from app.services.embeddings import chunk_text
from app.services.indexing import (
    tokenize_for_bm25,
    rebuild_all,
    get_collection,
    get_bm25_index,
    load_bm25_payload,
)


def test_bm25_tokenizer_keeps_hyphenated_terms_and_parts():
    assert tokenize_for_bm25("Post-hoc explainability") == ["post-hoc", "post", "hoc", "explainability"]


def test_chunk_text_overlap_and_ranges():
    text = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(text, max_tokens=20, overlap_tokens=5)

    assert [c["start_token"] for c in chunks] == [0, 15, 30]
    assert chunks[-1]["end_token"] == 50
    assert chunks[0]["chunk_text"].split()[-5:] == chunks[1]["chunk_text"].split()[:5]


def test_chunk_text_keeps_original_text():
    text = "Post-hoc XAI (e.g. SHAP) explains the model's decision. " * 10
    chunks = chunk_text(text, max_tokens=12, overlap_tokens=3)

    assert len(chunks) > 1
    for c in chunks:
        # Exact substring of the original: case, hyphens and punctuation preserved
        assert c["chunk_text"] in text
    assert chunks[0]["chunk_text"].startswith("Post-hoc XAI (e.g. SHAP)")


def test_chunk_text_falls_back_to_decode_without_offsets(fake_embedder, monkeypatch):
    monkeypatch.setattr(type(fake_embedder.tokenizer), "is_fast", False)
    chunks = chunk_text("Post-hoc XAI works", max_tokens=10, overlap_tokens=2)

    assert chunks[0]["chunk_text"] == "post-hoc xai works"


def test_chunk_text_is_capped_at_model_limit(fake_embedder):
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, max_tokens=512, overlap_tokens=128)

    limit = fake_embedder.max_seq_length - 2
    assert all(c["end_token"] - c["start_token"] <= limit for c in chunks)


def test_reindex_keeps_chroma_and_bm25_in_sync(indexed_papers):
    small = rebuild_all(max_tokens=16, overlap_tokens=2)
    large = rebuild_all(max_tokens=60, overlap_tokens=2)

    assert small["chunks"] > large["chunks"]

    # No stale chunks from the previous (smaller) chunking may remain
    chroma_ids = set(get_collection().get()["ids"])
    bm25_ids = set(load_bm25_payload()["ids"])
    assert chroma_ids == bm25_ids
    assert len(chroma_ids) == large["chunks"]


def test_bm25_index_is_cached_until_rebuild(indexed_papers):
    bm25_a, _ = get_bm25_index()
    bm25_b, _ = get_bm25_index()
    assert bm25_a is bm25_b

    rebuild_all(max_tokens=30, overlap_tokens=4)
    bm25_c, _ = get_bm25_index()
    assert bm25_c is not bm25_a
