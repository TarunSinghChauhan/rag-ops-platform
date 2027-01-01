"""Startup seeding adds the sample documents that are missing instead of giving up on a non-empty collection."""
import numpy as np
import pytest

from app.api import dashboard
from app.core.seed_data import SEED_DOCS

SEED_IDS = [doc_id for doc_id, _ in SEED_DOCS]


class FakeStore:
    """The few VectorStore methods seeding uses, backed by a dict."""

    def __init__(self, initial=None, fail_after=None):
        self.points = dict(initial or {})
        self.upserted = []
        self.fail_after = fail_after

    def count(self):
        return len(self.points)

    def existing_ids(self, point_ids):
        return {i for i in point_ids if i in self.points}

    def upsert(self, point_id, vector, payload):
        if self.fail_after is not None and len(self.upserted) >= self.fail_after:
            raise RuntimeError("qdrant timeout")
        self.upserted.append(point_id)
        self.points[point_id] = payload


@pytest.fixture
def seeding(monkeypatch):
    det = dashboard._drift_detector
    saved = det.baseline_centroid
    monkeypatch.setattr(dashboard, "run_eval", lambda: None)

    def use(store):
        monkeypatch.setattr(dashboard, "vector_store", store)
        return store

    yield use
    det.baseline_centroid = saved


def test_an_empty_collection_gets_every_sample_document(seeding):
    store = seeding(FakeStore())
    dashboard.seed_if_empty()
    assert sorted(store.upserted) == sorted(SEED_IDS)


def test_a_partly_seeded_collection_is_completed(seeding):
    store = seeding(FakeStore({i: {"text": "old", "source": "seed"} for i in SEED_IDS[:5]}))
    dashboard.seed_if_empty()
    assert sorted(store.upserted) == sorted(SEED_IDS[5:])  # only the missing ones
    assert set(store.points) == set(SEED_IDS)


def test_a_fully_seeded_collection_is_left_alone(seeding):
    edited = {"text": "a visitor's own text", "source": "user"}
    store = seeding(FakeStore({**{i: {"text": "x"} for i in SEED_IDS}, SEED_IDS[2]: edited}))
    dashboard.seed_if_empty()
    assert store.upserted == []
    assert store.points[SEED_IDS[2]] == edited


def test_a_collection_holding_only_other_documents_still_gets_the_samples(seeding):
    store = seeding(FakeStore({1000: {"text": "mine"}, 1001: {"text": "also mine"}}))
    dashboard.seed_if_empty()
    assert set(SEED_IDS) <= set(store.points)
    assert store.points[1000] == {"text": "mine"}


def test_a_start_interrupted_part_way_is_finished_by_the_next_start(seeding):
    store = seeding(FakeStore(fail_after=6))
    dashboard.seed_if_empty()  # Qdrant times out after 6 documents; the error is swallowed
    assert len(store.points) == 6

    store.fail_after = None  # the next start: Qdrant is healthy again
    dashboard.seed_if_empty()
    assert set(store.points) == set(SEED_IDS)


def test_the_baseline_is_still_set_when_the_store_is_down(seeding):
    class Down(FakeStore):
        def existing_ids(self, point_ids):
            raise RuntimeError("qdrant unreachable")

        def count(self):
            raise RuntimeError("qdrant unreachable")

    det = dashboard._drift_detector
    det.baseline_centroid = np.zeros(dashboard.embedder.dim, dtype=np.float32)
    seeding(Down())
    dashboard.seed_if_empty()
    assert det.baseline_ready is True

def test_existing_ids_asks_qdrant_once_and_returns_the_ids_found():
    from unittest.mock import MagicMock

    from tests.test_vector_store import make_store

    store, client = make_store(existing_collections=["rag_ops_docs"])
    client.retrieve.return_value = [MagicMock(id=1), MagicMock(id=3)]

    assert store.existing_ids([1, 2, 3]) == {1, 3}

    assert client.retrieve.call_count == 1
    _, kwargs = client.retrieve.call_args
    assert kwargs["ids"] == [1, 2, 3]
    assert kwargs["with_payload"] is False and kwargs["with_vectors"] is False
