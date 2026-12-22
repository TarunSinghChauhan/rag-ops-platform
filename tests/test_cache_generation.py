"""A query that overlaps an /index must not cache an answer computed from the old corpus."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.api.routes as routes_module
import app.main as main_module
from app.core.cache import QueryCache


class FakeRedis:
    """Just enough of Redis for QueryCache: get, setex, scan_iter, delete."""

    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key] = value

    def scan_iter(self, match=None, count=None):
        prefix = match.rstrip("*")
        return iter([k for k in list(self.data) if k.startswith(prefix)])

    def delete(self, *keys):
        for k in keys:
            self.data.pop(k, None)
        return len(keys)


def make_cache():
    with patch("app.core.cache.redis.Redis"):
        c = QueryCache(ttl_seconds=60)
    c.client = FakeRedis()
    return c


@pytest.fixture
def client():
    return TestClient(main_module.app)


@pytest.fixture
def fake_redis():
    fake = FakeRedis()
    with patch.object(routes_module.cache, "client", fake), \
         patch.object(routes_module._drift_detector, "add_embedding", return_value={"similarity": 0.5}):
        yield fake


def _hit(i):
    return MagicMock(id=i, score=0.9, payload={"text": f"doc {i}"})


def test_an_answer_computed_across_a_reindex_is_not_cached(client, fake_redis):
    calls = []

    def search(vector, top_k):
        calls.append(1)
        if len(calls) == 1:
            routes_module.cache.invalidate()     # an /index finishes while this search is running
        return [_hit(1)]

    with patch.object(routes_module.vector_store, "search", side_effect=search):
        first = client.post("/query", json={"query": "what is rag"}).json()
        second = client.post("/query", json={"query": "what is rag"}).json()

    assert first["cache_hit"] is False
    assert second["cache_hit"] is False          # the first answer was not stored
    assert len(calls) == 2


def test_a_query_that_starts_after_the_reindex_is_cached_normally(client, fake_redis):
    routes_module.cache.invalidate()
    search = MagicMock(return_value=[_hit(1)])
    with patch.object(routes_module.vector_store, "search", search):
        client.post("/query", json={"query": "what is rag"})
        second = client.post("/query", json={"query": "what is rag"}).json()
    assert second["cache_hit"] is True
    assert search.call_count == 1


def test_ordinary_repeat_queries_are_still_served_from_the_cache(client, fake_redis):
    search = MagicMock(return_value=[_hit(1), _hit(2)])
    with patch.object(routes_module.vector_store, "search", search):
        first = client.post("/query", json={"query": "vector databases"}).json()
        repeat = client.post("/query", json={"query": "vector databases"}).json()
    assert first["cache_hit"] is False and repeat["cache_hit"] is True
    assert repeat["results"] == first["results"]
    assert search.call_count == 1


def test_set_skips_a_result_from_before_an_invalidation():
    c = make_cache()
    before = c.generation
    c.invalidate()
    assert c.generation != before
    c.set("q", {"results": []}, 5, if_generation=before)
    assert c.client.data == {}
    c.set("q", {"results": []}, 5, if_generation=c.generation)
    assert len(c.client.data) == 1


def test_set_without_a_generation_behaves_as_before():
    c = make_cache()
    c.invalidate()
    c.set("q", {"results": []})
    assert len(c.client.data) == 1


def test_every_invalidate_changes_the_generation():
    c = make_cache()
    seen = {c.generation}
    for _ in range(3):
        c.invalidate()
        seen.add(c.generation)
    assert len(seen) == 4
