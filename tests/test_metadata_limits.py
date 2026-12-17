"""Index metadata is bounded: it is stored in Qdrant and echoed in every search hit."""
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import app.main as main_module
import app.api.routes as routes_module
from app.models.schemas import IndexRequest, MAX_METADATA_BYTES, MAX_METADATA_KEYS


@pytest.fixture
def client():
    return TestClient(main_module.app)


def _post(client, body):
    with patch.object(routes_module.vector_store, "count", return_value=0), \
         patch.object(routes_module.vector_store, "upsert") as upsert, \
         patch.object(routes_module.cache, "invalidate"):
        resp = client.post("/index", content=body, headers={"content-type": "application/json"})
    return resp, upsert


def test_oversized_metadata_is_rejected_and_nothing_is_stored(client):
    body = json.dumps({"doc_id": 1, "text": "hi", "metadata": {"blob": "x" * (MAX_METADATA_BYTES + 1)}})
    resp, upsert = _post(client, body)
    assert resp.status_code == 422
    upsert.assert_not_called()


def test_too_many_keys_is_rejected(client):
    meta = {f"k{i}": 1 for i in range(MAX_METADATA_KEYS + 1)}
    resp, upsert = _post(client, json.dumps({"doc_id": 1, "text": "hi", "metadata": meta}))
    assert resp.status_code == 422
    upsert.assert_not_called()


def test_deeply_nested_metadata_counts_towards_the_size(client):
    nested = {"a": [{"b": "y" * 500} for _ in range(20)]}
    resp, upsert = _post(client, json.dumps({"doc_id": 1, "text": "hi", "metadata": nested}))
    assert resp.status_code == 422
    upsert.assert_not_called()


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(client, literal):
    body = '{"doc_id": 1, "text": "hi", "metadata": {"score": %s}}' % literal
    resp, upsert = _post(client, body)
    assert resp.status_code == 422
    upsert.assert_not_called()


def test_ordinary_metadata_still_works(client):
    meta = {"source": "wiki", "tags": ["a", "b"], "year": 2024, "ok": True, "note": None, "title": "caf\u00e9"}
    resp, upsert = _post(client, json.dumps({"doc_id": 1, "text": "hi", "metadata": meta}))
    assert resp.status_code == 200
    assert upsert.call_args.args[2] == {**meta, "text": "hi"}


def test_limits_are_inclusive():
    at_keys = {f"k{i}": 1 for i in range(MAX_METADATA_KEYS)}
    assert IndexRequest(doc_id=1, text="x", metadata=at_keys).metadata == at_keys
    overhead = len(json.dumps({"s": ""}))
    exact = {"s": "x" * (MAX_METADATA_BYTES - overhead)}
    assert len(json.dumps(exact).encode()) == MAX_METADATA_BYTES
    IndexRequest(doc_id=1, text="x", metadata=exact)
    with pytest.raises(ValidationError):
        IndexRequest(doc_id=1, text="x", metadata={"s": "x" * (MAX_METADATA_BYTES - overhead + 1)})


def test_size_is_measured_in_bytes_not_characters():
    # 3-byte characters: under the limit by character count, over it in UTF-8 bytes
    with pytest.raises(ValidationError):
        IndexRequest(doc_id=1, text="x", metadata={"s": "\u20ac" * (MAX_METADATA_BYTES // 2)})


def test_422_does_not_echo_the_rejected_input(client):
    big = "x" * (MAX_METADATA_BYTES + 1)
    resp, _ = _post(client, json.dumps({"doc_id": 1, "text": "hi", "metadata": {"blob": big}}))
    assert resp.status_code == 422
    assert big not in resp.text
    assert resp.json()["detail"][0]["loc"] == ["body", "metadata"]


def test_other_validation_errors_keep_their_shape(client):
    resp = client.post("/query", json={"query": "", "top_k": 5})
    assert resp.status_code == 422
    err = resp.json()["detail"][0]
    assert err["loc"] == ["body", "query"] and err["type"] and err["msg"]
    assert "input" not in err


def test_default_metadata_is_unchanged():
    assert IndexRequest(doc_id=1, text="x").metadata == {}
