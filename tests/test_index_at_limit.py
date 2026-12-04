from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.api.routes as routes_module
from app.core.qdrant_client import VectorStore


@pytest.fixture
def client():
    return TestClient(main_module.app)


def _at_limit(monkeypatch, exists):
    monkeypatch.setenv("MAX_DOCS", "3")
    return (
        patch.object(routes_module.vector_store, "count", return_value=3),
        patch.object(routes_module.vector_store, "exists", create=True, **exists),
        patch.object(routes_module.vector_store, "upsert"),
        patch.object(routes_module.cache, "invalidate"),
    )


def test_reindexing_an_existing_doc_is_allowed_at_the_limit(client, monkeypatch):
    c, e, u, i = _at_limit(monkeypatch, {"return_value": True})
    with c, e, u as upsert, i as invalidate:
        resp = client.post("/index", json={"doc_id": 2, "text": "corrected text"})
    assert resp.status_code == 200
    upsert.assert_called_once()
    invalidate.assert_called_once()


def test_a_new_doc_is_still_refused_at_the_limit(client, monkeypatch):
    c, e, u, i = _at_limit(monkeypatch, {"return_value": False})
    with c, e, u as upsert, i:
        resp = client.post("/index", json={"doc_id": 99, "text": "brand new"})
    assert resp.status_code == 429
    upsert.assert_not_called()


def test_if_existence_cannot_be_checked_the_limit_still_holds(client, monkeypatch):
    c, e, u, i = _at_limit(monkeypatch, {"side_effect": RuntimeError("qdrant down")})
    with c, e, u as upsert, i:
        resp = client.post("/index", json={"doc_id": 2, "text": "x"})
    assert resp.status_code == 429
    upsert.assert_not_called()


def test_under_the_limit_exists_is_not_consulted(client, monkeypatch):
    monkeypatch.setenv("MAX_DOCS", "3")
    with patch.object(routes_module.vector_store, "count", return_value=1), \
         patch.object(routes_module.vector_store, "exists", create=True) as exists, \
         patch.object(routes_module.vector_store, "upsert"), \
         patch.object(routes_module.cache, "invalidate"):
        resp = client.post("/index", json={"doc_id": 5, "text": "fine"})
    assert resp.status_code == 200
    exists.assert_not_called()


def _store():
    with patch("app.core.qdrant_client.QdrantClient") as cls:
        client = MagicMock()
        client.get_collections.return_value.collections = []
        cls.return_value = client
        return VectorStore(), client


def test_vector_store_exists_reflects_retrieve():
    store, client = _store()
    client.retrieve.return_value = [MagicMock()]
    assert store.exists(7) is True
    _, kw = client.retrieve.call_args
    assert kw["ids"] == [7] and kw["collection_name"] == store.collection
    client.retrieve.return_value = []
    assert store.exists(7) is False
