from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class _CacheEntry(Generic[T]):
    value: T
    expires_at: float


class TTLCache(Generic[T]):
    """Thread-safe in-memory key-value cache with per-entry TTL expiration."""

    def __init__(self, default_ttl_seconds: int = 900) -> None:
        self._default_ttl = default_ttl_seconds
        self._store: dict[str, _CacheEntry[T]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> T | None:
        """Return cached value if present and unexpired, otherwise None."""
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                del self._store[key]
                return None
            return entry.value

    def set(self, key: str, value: T, ttl_seconds: int | None = None) -> None:
        """Store value with TTL expiration."""
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        expires_at = time.monotonic() + max(1, ttl)
        with self._lock:
            self._store[key] = _CacheEntry(value=value, expires_at=expires_at)

    def invalidate(self, key: str) -> None:
        """Remove a key from the cache if present."""
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        """Count currently unexpired entries."""
        now = time.monotonic()
        with self._lock:
            expired = [k for k, v in self._store.items() if v.expires_at <= now]
            for k in expired:
                del self._store[k]
            return len(self._store)


class TickerLockManager:
    """Manage per-ticker asyncio locks to prevent duplicate concurrent training."""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._guard = threading.Lock()

    def get_lock(self, ticker: str) -> asyncio.Lock:
        """Return the asyncio.Lock dedicated to a normalized ticker symbol."""
        key = ticker.upper()
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[key] = lock
            return lock
