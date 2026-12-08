"""A bad value in the cache must be a miss, not a 500 on every repeat of that query."""
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.api.routes as routes_module
from app.core.cache import QueryCache


@pytest.fixture
def cache():
    with patch("app.core.cache.redis.Redis") as cls:
        client = MagicMock()
        cls.return_value = client
        c = QueryCache()
        c.client = client
        yield c


@pytest.fixture
def client():
    return TestClient(main_module.app)


@pytest.mark.parametrize("raw", ["{not json", "", "\x00", "{\"a\": "])
def test_unparseable_value_is_a_miss(cache, raw):
    cache.client.get.return_value = raw
    assert cache.get("q") is None
    assert cache.stats()["hits"] == 0 and (cache.stats()["misses"] == 1 or raw == "")


def test_a_good_value_still_counts_as_a_hit(cache):
    cache.client.get.return_value = json.dumps({"results": []})
    assert cache.get("q") == {"results": []}
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 0


def test_mark_unusable_moves_a_hit_to_a_miss(cache):
    cache.client.get.return_value = json.dumps({"x": 1})
    cache.get("q")
    cache.mark_unusable()
    assert cache.stats()["hits"] == 0 and cache.stats()["misses"] == 1


def _fake_hit(h_id=1):
    h = MagicMock()
    h.id, h.score, h.payload = h_id, 0.9, {"text": "fresh"}
    return h


@pytest.mark.parametrize("entry", [
    {}, {"results": None}, {"results": "oops"}, {"results": [1, 2]}, {"results": [{"nope": 1}]},
    [], {"answer": "42"},
])
def test_a_malformed_cached_entry_is_recomputed_not_a_500(client, entry):
    with patch.object(routes_module.cache, "get", return_value=entry), \
         patch.object(routes_module.cache, "set") as set_, \
         patch.object(routes_module.cache, "mark_unusable") as unusable, \
         patch.object(routes_module.vector_store, "search", return_value=[_fake_hit()]):
        resp = client.post("/query", json={"query": "what is rag", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["cache_hit"] is False
    assert body["results"][0]["payload"]["text"] == "fresh"
    set_.assert_called_once()           # the bad entry is overwritten
    if entry:                           # an empty entry was never treated as a hit
        unusable.assert_called_once()


def test_a_good_cached_entry_is_still_served(client):
    entry = {"results": [{"doc_id": 7, "score": 0.5, "payload": {"text": "cached"}}]}
    with patch.object(routes_module.cache, "get", return_value=entry), \
         patch.object(routes_module.vector_store, "search") as search:
        resp = client.post("/query", json={"query": "what is rag"})
    assert resp.status_code == 200
    assert resp.json()["cache_hit"] is True
    assert resp.json()["results"][0]["doc_id"] == 7
    search.assert_not_called()
