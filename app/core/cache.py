"""
Redis cache wrapper for repeated-query caching. Uses REDIS_URL (Upstash) when
set, otherwise a local Redis. Tracks hit/miss counts for the ops dashboard.
"""
import os
import json
import hashlib
import redis


class QueryCache:
    def __init__(self, ttl_seconds: int = 3600):
        url = os.getenv("REDIS_URL")
        if url:
            self.client = redis.from_url(
                url,
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )
        else:
            self.client = redis.Redis(
                host=os.getenv("REDIS_HOST", "localhost"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                decode_responses=True,
                socket_timeout=5,
                socket_connect_timeout=5,
            )
        self.ttl = ttl_seconds
        self.hits = 0
        self.misses = 0
        # Bumped by every invalidate(). A query reads it before searching and only caches its
        # answer if it is unchanged afterwards (see set), so an answer computed from the corpus
        # as it was before an /index cannot be cached after that /index has cleared the cache.
        self._generation = 0

    @staticmethod
    def _key(query: str, top_k: int = 5) -> str:
        # top_k is part of the key: a cached 1-result answer must not be served to a
        # request that asked for 10 results for the same text.
        material = f"{top_k}\n{query}"
        return "ragops:query:" + hashlib.sha256(material.encode("utf-8")).hexdigest()

    def get(self, query: str, top_k: int = 5):
        try:
            raw = self.client.get(self._key(query, top_k))
        except redis.RedisError:
            return None  # cache outage should never break a query
        if raw:
            try:
                value = json.loads(raw)
            except ValueError:
                # A truncated or foreign value under our key. It used to raise out of get() and
                # fail the query with a 500 on every repeat until the TTL expired. Treat it as
                # a miss; the fresh result stored afterwards overwrites it.
                self.misses += 1
                return None
            self.hits += 1
            return value
        self.misses += 1
        return None

    @property
    def generation(self) -> int:
        """Changes whenever the cache is invalidated (this process only)."""
        return self._generation

    def ping(self) -> None:
        """Raises if Redis cannot be reached."""
        self.client.ping()

    def mark_unusable(self) -> None:
        """The caller could not use a value get() returned as a hit: count it as a miss."""
        if self.hits:
            self.hits -= 1
        self.misses += 1

    def set(self, query: str, result: dict, top_k: int = 5, if_generation: int | None = None):
        """Cache a result. With if_generation, skip it when the cache was invalidated since the
        caller read that generation: the result may then describe the old corpus, and a stale
        entry would be served for the whole TTL (an hour by default)."""
        if if_generation is not None and if_generation != self._generation:
            return
        try:
            self.client.setex(self._key(query, top_k), self.ttl, json.dumps(result))
        except redis.RedisError:
            pass

    def invalidate(self) -> int:
        """Delete every cached query result; returns how many were removed.

        Cached answers are keyed by query text and top_k only, so once the corpus changes
        they are stale for up to the TTL (an hour by default): a freshly indexed document
        would not show up in any query that had been asked before. Only keys under this
        cache's own prefix are touched. A Redis outage is not an error here, same as get/set.
        """
        self._generation += 1  # first, so a query already searching sees that it is out of date
        removed = 0
        batch: list[str] = []
        try:
            for key in self.client.scan_iter(match="ragops:query:*", count=200):
                batch.append(key)
                if len(batch) >= 200:
                    self.client.delete(*batch)
                    removed += len(batch)
                    batch = []
            if batch:
                self.client.delete(*batch)
                removed += len(batch)
        except redis.RedisError:
            pass
        return removed

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }
