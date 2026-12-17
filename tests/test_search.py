from app.services.search import hybrid_search


def test_one_result_per_paper(indexed_papers):
    items = hybrid_search("explanations", top_k=5, alpha=0.7)
    urls = [it["abs_url"] for it in items]

    assert len(urls) == len(set(urls))
    assert len(items) == 5


def test_every_result_has_both_raw_scores(indexed_papers):
    for alpha in (0.0, 0.5, 1.0):
        for it in hybrid_search("counterfactual decision", top_k=5, alpha=alpha):
            ex = it["explain"]
            assert ex["semantic_raw_cosine"] is not None
            assert ex["lexical_raw_bm25"] is not None
            assert 0.0 <= it["score"] <= 1.0


def test_relevant_paper_ranks_first(indexed_papers):
    lexical = hybrid_search("counterfactual", top_k=3, alpha=0.0)
    semantic = hybrid_search("counterfactual explanations flip decision", top_k=3, alpha=1.0)

    assert lexical[0]["title"] == "Paper 1"
    assert semantic[0]["title"] == "Paper 1"


def test_empty_query_returns_nothing(indexed_papers):
    assert hybrid_search("   ", top_k=5, alpha=0.7) == []
