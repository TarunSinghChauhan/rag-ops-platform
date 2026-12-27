"""Concurrent requests share one DriftDetector: they must not corrupt it or crash each other."""
import sys
import threading

import numpy as np
import pytest

from app.api import dashboard
from app.core.drift import DriftDetector
from app.core.metrics import drift_history

DIM = 64


def unit(i):
    v = np.zeros(DIM, dtype=np.float32)
    v[i % DIM] = 1.0
    return v


@pytest.fixture
def fast_switching():
    """Make the interpreter switch threads very often so the race shows up reliably."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(old)


def run_threads(targets):
    errors = []

    def wrap(fn):
        def inner():
            try:
                fn()
            except Exception as exc:  # the thing under test is "no exception"
                errors.append(f"{type(exc).__name__}: {exc}")
        return inner

    threads = [threading.Thread(target=wrap(t)) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


def test_concurrent_queries_do_not_crash_and_every_one_is_counted(fast_switching):
    # a baseline far from the queries, so every judged query is drift
    detector = DriftDetector(np.ones(DIM, dtype=np.float32), window_size=50, max_events=10_000)
    threads, per_thread = 8, 300

    def work():
        for _ in range(per_thread):
            detector.add_embedding(unit(0))

    errors = run_threads([work] * threads)

    assert errors == []
    assert len(detector.window) == 50
    # the first 49 are warming up (no verdict); every later one is a drift event
    assert detector.total_events == threads * per_thread - 49
    assert len(detector.drift_events) == detector.total_events


def test_metrics_can_be_read_while_queries_append_to_the_history(fast_switching):
    drift_history.clear()
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            drift_history.append(0.5 + (i % 10) / 100)
            i += 1

    def reader():
        try:
            for _ in range(300):
                assert len(dashboard.metrics()["drift"]["history"]) <= 100
        finally:
            stop.set()

    errors = run_threads([writer, reader])
    drift_history.clear()
    assert errors == []


def test_the_centroid_can_be_read_while_queries_arrive(fast_switching):
    detector = DriftDetector(np.ones(DIM, dtype=np.float32), window_size=50)
    stop = threading.Event()
    seen = []

    def writer():
        i = 0
        while not stop.is_set():
            detector.add_embedding(unit(i))
            i += 1

    def reader():
        try:
            for _ in range(300):
                seen.append(detector.current_centroid())
                detector.reindex_baseline()
        finally:
            stop.set()

    errors = run_threads([writer, writer, reader])
    assert errors == []
    assert all(c is None or c.shape == (DIM,) for c in seen)


def test_current_centroid_is_none_for_an_empty_window_and_the_mean_otherwise():
    detector = DriftDetector(np.ones(DIM, dtype=np.float32), window_size=10)
    assert detector.current_centroid() is None
    detector.add_embedding(unit(0))
    detector.add_embedding(unit(1))
    expected = (unit(0) + unit(1)) / 2
    assert np.allclose(detector.current_centroid(), expected)


def test_reset_empties_the_window_and_the_events_together():
    detector = DriftDetector(np.ones(DIM, dtype=np.float32), window_size=2)
    for i in range(5):
        detector.add_embedding(unit(0))
    assert detector.window and detector.total_events > 0
    detector.reset()
    assert len(detector.window) == 0
    assert detector.drift_events == [] and detector.total_events == 0
    assert detector.reindex_baseline() is False  # nothing left to reset the baseline to


def test_reindex_baseline_still_uses_the_window_mean():
    detector = DriftDetector(np.ones(DIM, dtype=np.float32), window_size=10)
    detector.add_embedding(unit(3))
    assert detector.reindex_baseline() is True
    assert np.allclose(detector.baseline_centroid, unit(3))
