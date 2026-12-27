"""
Embedding drift detection.

Tracks a rolling window of recent query/document embeddings and compares their
centroid against a baseline centroid (computed at index time) using cosine
similarity. When similarity falls below a threshold, a drift event fires and
callers can trigger automated re-indexing.
"""
import threading
from collections import deque
import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class DriftDetector:
    def __init__(self, baseline_centroid: np.ndarray, window_size: int = 50,
                 threshold: float = 0.85, min_samples: int | None = None,
                 max_events: int = 1000):
        self.baseline_centroid = baseline_centroid
        self.window: deque[np.ndarray] = deque(maxlen=window_size)
        self.threshold = threshold
        # No drift verdict until this many embeddings are in the window. With the
        # default (a full window) the centroid is a real sample of recent traffic; a
        # window of one or two queries is never close to the baseline centroid, so
        # judging it would raise a false alarm on the first requests after every start
        # or reset. Clamped to 1..window_size.
        wanted = window_size if min_samples is None else min_samples
        self.min_samples = max(1, min(wanted, window_size))
        # Only the most recent max_events events are kept (a long drift would otherwise
        # add one per query forever); total_events keeps counting past the cap.
        self.max_events = max_events
        self.drift_events: list[dict] = []
        self.total_events = 0
        # The endpoints are plain `def` functions, so FastAPI runs them on a thread pool and
        # several requests reach this object at once. Iterating the window while another
        # thread appends to it raises "deque mutated during iteration" (a 500 on /query),
        # and `total_events += 1` is not atomic. Everything that changes or reads the window,
        # the events or the baseline goes through this lock.
        self._lock = threading.Lock()

    @property
    def baseline_ready(self) -> bool:
        """False while the baseline is still the all-zero placeholder (never seeded)."""
        return float(np.linalg.norm(self.baseline_centroid)) > 0

    def add_embedding(self, vector: np.ndarray) -> dict:
        with self._lock:
            return self._add_embedding(vector)

    def _add_embedding(self, vector: np.ndarray) -> dict:
        self.window.append(vector)
        warming_up = len(self.window) < self.min_samples

        if not self.baseline_ready:
            # Nothing to compare against. cosine_similarity() returns 0.0 for a zero vector, which
            # used to be reported as a real similarity of 0 and flagged as drift on every query
            # (for example when startup seeding failed and the baseline stayed zero).
            return {
                "similarity": None,
                "threshold": self.threshold,
                "drifted": False,
                "warming_up": warming_up,
                "baseline_unset": True,
                "window_size": len(self.window),
            }

        current_centroid = np.mean(np.stack(self.window), axis=0)
        similarity = cosine_similarity(self.baseline_centroid, current_centroid)
        drifted = (not warming_up) and similarity < self.threshold

        result = {
            "similarity": similarity,
            "threshold": self.threshold,
            "drifted": drifted,
            "warming_up": warming_up,
            "window_size": len(self.window),
        }

        if drifted:
            self.total_events += 1
            self.drift_events.append(result)
            if len(self.drift_events) > self.max_events:
                del self.drift_events[: len(self.drift_events) - self.max_events]

        return result

    def clear_events(self):
        """Forget recorded drift events and the running total (used by the demo reset)."""
        with self._lock:
            self.drift_events.clear()
            self.total_events = 0

    def reset(self):
        """Empty the window and forget the events, as one step (used by the demo reset)."""
        with self._lock:
            self.window.clear()
            self.drift_events.clear()
            self.total_events = 0

    def current_centroid(self) -> np.ndarray | None:
        """Mean of the embeddings in the window right now, or None when the window is empty."""
        with self._lock:
            if not self.window:
                return None
            return np.mean(np.stack(self.window), axis=0)

    def reindex_baseline(self) -> bool:
        """Call after re-indexing to reset baseline to the current window centroid.

        Returns False (and changes nothing) when the window is empty, so callers can tell
        a real reset from a no-op.
        """
        with self._lock:
            if not self.window:
                return False
            self.baseline_centroid = np.mean(np.stack(self.window), axis=0)
            return True
