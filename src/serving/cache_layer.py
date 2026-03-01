"""
In-memory LRU cache layer for low-latency model serving.

Simulates a Redis-style caching strategy used in production
recommendation systems. Caches user recommendations with TTL
to reduce model inference calls while keeping results fresh.
"""

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class CacheEntry:
    """A single cache entry with TTL tracking."""
    value: Any
    created_at: float
    ttl_seconds: float
    hit_count: int = 0

    @property
    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl_seconds


@dataclass
class CacheStats:
    """Cache performance metrics."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    total_entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "total_entries": self.total_entries,
            "hit_rate": round(self.hit_rate, 4),
        }


class RecommendationCache:
    """
    Thread-safe LRU cache with TTL for recommendation results.

    Designed for the serving layer where:
    - Popular users' recommendations are cached to reduce p99 latency
    - TTL ensures recommendations stay fresh (e.g., 5 min default)
    - LRU eviction keeps memory bounded
    - Cache key includes model version for safe deployments
    """

    def __init__(self, max_size: int = 10_000, default_ttl: int = 300):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = Lock()
        self._stats = CacheStats()

    def _make_key(self, user_id: str, model_version: str = "v1", **kwargs) -> str:
        """Generate a deterministic cache key."""
        key_parts = f"{user_id}:{model_version}:{sorted(kwargs.items())}"
        return hashlib.md5(key_parts.encode()).hexdigest()

    def get(self, user_id: str, model_version: str = "v1", **kwargs) -> Any | None:
        """
        Retrieve cached recommendations for a user.

        Returns None on cache miss or expired entry.
        """
        key = self._make_key(user_id, model_version, **kwargs)

        with self._lock:
            if key not in self._cache:
                self._stats.misses += 1
                return None

            entry = self._cache[key]

            if entry.is_expired:
                del self._cache[key]
                self._stats.expirations += 1
                self._stats.misses += 1
                self._stats.total_entries = len(self._cache)
                return None

            # Move to end (most recently used)
            self._cache.move_to_end(key)
            entry.hit_count += 1
            self._stats.hits += 1
            return entry.value

    def put(
        self,
        user_id: str,
        value: Any,
        model_version: str = "v1",
        ttl: int | None = None,
        **kwargs,
    ) -> None:
        """Cache recommendation results for a user."""
        key = self._make_key(user_id, model_version, **kwargs)
        ttl = ttl or self.default_ttl

        with self._lock:
            # Remove if exists (to update position)
            if key in self._cache:
                del self._cache[key]

            # Evict LRU if at capacity
            while len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)
                self._stats.evictions += 1

            self._cache[key] = CacheEntry(
                value=value,
                created_at=time.time(),
                ttl_seconds=ttl,
            )
            self._stats.total_entries = len(self._cache)

    def invalidate(self, user_id: str, model_version: str = "v1", **kwargs) -> bool:
        """Remove a specific cache entry. Returns True if entry existed."""
        key = self._make_key(user_id, model_version, **kwargs)
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                self._stats.total_entries = len(self._cache)
                return True
            return False

    def invalidate_all(self) -> int:
        """Clear entire cache. Returns number of entries removed."""
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
            self._stats.total_entries = 0
            return count

    def get_stats(self) -> dict:
        """Return cache performance metrics."""
        with self._lock:
            self._stats.total_entries = len(self._cache)
            return self._stats.to_dict()

    def cleanup_expired(self) -> int:
        """Remove all expired entries. Returns count of removed entries."""
        with self._lock:
            expired_keys = [k for k, v in self._cache.items() if v.is_expired]
            for key in expired_keys:
                del self._cache[key]
            self._stats.expirations += len(expired_keys)
            self._stats.total_entries = len(self._cache)
            return len(expired_keys)
