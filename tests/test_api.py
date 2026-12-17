from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import settings
from app.routes import router
from app.schemas import IngestRequest, SearchRequest

client = TestClient(FastAPI(routes=router.routes))


def test_invalid_ingest_scope_is_rejected():
    # The UI used to send "title"/"abstract"; only the documented values are valid
    resp = client.post("/ingest", json={"query": "xai", "scope": "title"})
    assert resp.status_code == 422


def test_schema_defaults_come_from_settings():
    req = SearchRequest(query="x")
    assert req.top_k == settings.TOP_K_DEFAULT
    assert req.alpha == settings.ALPHA_DEFAULT
    assert IngestRequest(query="x").scope == "abstracts"


def test_search_endpoint(indexed_papers):
    resp = client.post("/search", json={"query": "feature attribution", "top_k": 3})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) == 3
    assert items[0]["title"] == "Paper 2"
