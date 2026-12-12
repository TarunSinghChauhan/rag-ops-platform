"""/health must say when a dependency is down instead of always answering ok."""
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
import app.api.routes as routes_module
from app.core.cache import QueryCache
from app.core.qdrant_client import VectorStore


@pytest.fixture
def client():
    return TestClient(main_module.app)


def health(client, qdrant=None, redis=None):
    with patch.object(routes_module.vector_store, "ping", side_effect=qdrant), \
         patch.object(routes_module.cache, "ping", side_effect=redis):
        return client.get("/health")


def test_everything_up_is_ok(client):
    resp = health(client)
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "qdrant": "ok", "redis": "ok"}


def test_qdrant_down_is_503_and_named(client):
    resp = health(client, qdrant=ConnectionError("refused"))
    assert resp.status_code == 503
    assert resp.json() == {"status": "unavailable", "qdrant": "unreachable", "redis": "ok"}


def test_redis_down_is_degraded_but_still_200(client):
    resp = health(client, redis=ConnectionError("refused"))
    assert resp.status_code == 200
    assert resp.json() == {"status": "degraded", "qdrant": "ok", "redis": "unreachable"}


def test_both_down_is_503(client):
    resp = health(client, qdrant=TimeoutError(), redis=ConnectionError())
    assert resp.status_code == 503
    assert resp.json()["qdrant"] == "unreachable" and resp.json()["redis"] == "unreachable"


def test_the_error_text_is_not_returned(client):
    resp = health(client, qdrant=ConnectionError("https://u:secret@qdrant.example"))
    assert "secret" not in resp.text


def test_vector_store_ping_calls_qdrant_and_propagates_failure():
    with patch("app.core.qdrant_client.QdrantClient") as cls:
        client = MagicMock()
        client.get_collections.return_value.collections = []
        cls.return_value = client
        store = VectorStore()
    client.get_collections.reset_mock()
    store.ping()
    client.get_collections.assert_called_once()
    client.get_collections.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError):
        store.ping()


def test_cache_ping_calls_redis_and_propagates_failure():
    with patch("app.core.cache.redis.Redis") as cls:
        client = MagicMock()
        cls.return_value = client
        cache = QueryCache()
    cache.ping()
    client.ping.assert_called_once()
    client.ping.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError):
        cache.ping()
