import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import settings
from app.routes import router
from app.services import rag
from app.services.llm import LLMRequestError

client = TestClient(FastAPI(routes=router.routes))


@pytest.fixture
def llm(monkeypatch):
    """Configured fake LLM that records the prompt and cites [1] and [2-3]."""
    calls = []

    def fake_chat(messages):
        calls.append(messages)
        return "Counterfactuals change the input to flip the decision [1]. See also [2-3] and [9]."

    monkeypatch.setattr(settings, "LLM_MODEL", "fake-model")
    monkeypatch.setattr(rag, "chat_completion", fake_chat)
    return calls


def test_citation_parsing():
    assert rag.extract_citations("a [1] b [2, 4] c [3-5] d [9] e [0] [1;2]", 5) == {1, 2, 3, 4, 5}


def test_ask_returns_grounded_answer_with_sources(indexed_papers, llm, monkeypatch):
    monkeypatch.setattr(settings, "RAG_MIN_COSINE", 0.0)  # this test is about citations, not the threshold
    resp = client.post("/ask", json={"question": "counterfactual explanations", "top_k": 4})
    assert resp.status_code == 200
    data = resp.json()

    assert data["model"] == "fake-model"
    assert [s["ref"] for s in data["sources"]] == [1, 2, 3, 4]
    assert [s["cited"] for s in data["sources"]] == [True, True, True, False]  # [9] is ignored
    assert len({s["abs_url"] for s in data["sources"]}) == 4  # distinct papers

    # The prompt contains the numbered sources and the question
    user_msg = llm[0][1]["content"]
    assert "[1] Title: Paper 1" in user_msg
    assert "Question: counterfactual explanations" in user_msg


def test_ask_without_llm_returns_503(indexed_papers, monkeypatch):
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    resp = client.post("/ask", json={"question": "anything"})
    assert resp.status_code == 503


def test_llm_failure_returns_502(indexed_papers, monkeypatch):
    def failing_chat(messages):
        raise LLMRequestError("provider down")

    monkeypatch.setattr(settings, "LLM_MODEL", "fake-model")
    monkeypatch.setattr(rag, "chat_completion", failing_chat)
    resp = client.post("/ask", json={"question": "counterfactual"})
    assert resp.status_code == 502


def test_no_context_means_no_llm_call(indexed_papers, llm, monkeypatch):
    monkeypatch.setattr(settings, "RAG_MIN_COSINE", 2.0)  # filters out every source
    resp = client.post("/ask", json={"question": "counterfactual"})

    assert resp.status_code == 200
    assert resp.json()["sources"] == []
    assert resp.json()["answer"] == rag.NO_CONTEXT_ANSWER
    assert llm == []


def test_unrelated_question_is_not_sent_to_llm(indexed_papers, llm):
    # Normalized hybrid scores are always high for the best candidate;
    # the raw cosine threshold must still reject an unrelated question.
    resp = client.post("/ask", json={"question": "best recipe for chocolate cake"})

    assert resp.status_code == 200
    assert resp.json()["sources"] == []
    assert llm == []


def test_sources_report_max_cosine(indexed_papers, llm):
    data = client.post("/ask", json={"question": "counterfactual explanations"}).json()
    for s in data["sources"]:
        assert s["explain"]["max_cosine"] >= settings.RAG_MIN_COSINE
