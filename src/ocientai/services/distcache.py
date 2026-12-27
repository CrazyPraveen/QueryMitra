"""Distributed cache + scheduler-lock adapters (Redis-optional).

In-memory is the default and needs nothing installed. Redis is used
only when explicitly configured (``[scale] cache_backend = "redis"`` /
``scheduler_lock = "redis"``, or ``OA_REDIS_URL`` via the factories)
and the ``redis`` package is importable -- it is imported lazily, never
at module import time, so there is no hard dependency. Any Redis
failure at construction (missing package, unreachable server) falls
back to the in-memory adapter with a warning, unless ``strict=True``.

Values must be JSON-serialisable (the in-memory adapter deep-copies to
match Redis isolation semantics). Locks are advisory, token-owned and
TTL-bounded: a crashed holder's lock expires instead of wedging the
scheduler, and only the token owner can release/extend it. The
in-memory lock only coordinates within one process -- use Redis when
running multiple replicas.
"""
from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get

log = get_logger("distcache")

__all__ = [
    "InMemoryCache",
    "RedisCache",
    "InMemorySchedulerLock",
    "RedisSchedulerLock",
    "LockHandle",
    "make_cache",
    "make_scheduler_lock",
    "make_distributed",
]

_MISSING = object()


def _encode(value: Any) -> str:
    return json.dumps(value, default=str)


def _decode(raw: Any) -> Any:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


class InMemoryCache:
    """Thread-safe TTL + LRU cache; the zero-dependency default."""

    backend = "memory"

    def __init__(self, maxsize: int = 1024, default_ttl_seconds: float | None = None,
                 clock=time.monotonic, max_bytes: int | None = None) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self.maxsize = maxsize
        # Byte budget, not just entry count: 1,024 wide answer payloads
        # is unbounded memory. 0/None = entry cap only (explicit opt-out).
        self.max_bytes = int(max_bytes) if max_bytes else None
        self._bytes = 0
        self._sizes: dict[str, int] = {}
        self.default_ttl_seconds = default_ttl_seconds
        self._clock = clock
        self._data: OrderedDict[str, tuple[Any, float | None]] = OrderedDict()
        self._lock = threading.Lock()
        self._stats = {"hits": 0, "misses": 0, "sets": 0, "deletes": 0,
                       "evictions": 0, "errors": 0}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return default
            value, expires_at = entry
            if expires_at is not None and expires_at <= self._clock():
                del self._data[key]
                self._bytes -= self._sizes.pop(key, 0)
                self._stats["misses"] += 1
                return default
            self._data.move_to_end(key)
            self._stats["hits"] += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> bool:
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        expires_at = None if ttl is None else self._clock() + ttl
        size = len(_encode(value).encode("utf-8", "replace"))
        if self.max_bytes and size > self.max_bytes:
            return False  # single oversized payload never cached
        with self._lock:
            self._bytes -= self._sizes.pop(key, 0)
            self._data[key] = (copy.deepcopy(value), expires_at)
            self._data.move_to_end(key)
            self._sizes[key] = size
            self._bytes += size
            while len(self._data) > self.maxsize or (
                    self.max_bytes and self._bytes > self.max_bytes
                    and len(self._data) > 1):
                old_key, _ = self._data.popitem(last=False)
                self._bytes -= self._sizes.pop(old_key, 0)
                self._stats["evictions"] += 1
            self._stats["sets"] += 1
        return True

    def delete(self, key: str) -> bool:
        with self._lock:
            existed = self._data.pop(key, None) is not None
            if existed:
                self._bytes -= self._sizes.pop(key, 0)
            if existed:
                self._stats["deletes"] += 1
            return existed

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._sizes.clear()
            self._bytes = 0

    def __contains__(self, key: str) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"backend": self.backend, "size": len(self._data),
                    "maxsize": self.maxsize, "bytes": self._bytes,
                    "max_bytes": self.max_bytes, **self._stats}


class RedisCache:
    """Redis-backed cache. ``client`` is injectable (tests/fakes); when
    omitted, ``redis`` is imported lazily and connected via ``url``."""

    backend = "redis"

    def __init__(self, url: str = "redis://localhost:6379/0", *,
                 client: Any = None, prefix: str = "ocientai:",
                 default_ttl_seconds: float | None = None) -> None:
        if client is None:
            import redis  # lazy: optional dependency, only on this path

            client = redis.Redis.from_url(url, socket_connect_timeout=2,
                                          socket_timeout=5)
            client.ping()  # fail fast so the factory can fall back
        self._client = client
        self.prefix = prefix
        self.default_ttl_seconds = default_ttl_seconds
        self._stats = {"hits": 0, "misses": 0, "sets": 0, "deletes": 0,
                       "evictions": 0, "errors": 0}
        self._lock = threading.Lock()

    @property
    def client(self) -> Any:
        return self._client

    def _key(self, key: str) -> str:
        return f"{self.prefix}cache:{key}"

    def _bump(self, name: str) -> None:
        with self._lock:
            self._stats[name] += 1

    def get(self, key: str, default: Any = None) -> Any:
        try:
            raw = self._client.get(self._key(key))
        except Exception as exc:  # cache must never break the caller
            log.warning("redis cache get failed for %r: %s", key, exc)
            self._bump("errors")
            return default
        if raw is None:
            self._bump("misses")
            return default
        try:
            value = _decode(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            log.warning("redis cache value for %r is not JSON: %s", key, exc)
            self._bump("errors")
            return default
        self._bump("hits")
        return value

    def set(self, key: str, value: Any, ttl_seconds: float | None = None) -> bool:
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        try:
            if ttl is not None and ttl > 0:
                self._client.set(self._key(key), _encode(value),
                                 px=max(1, int(ttl * 1000)))
            else:
                self._client.set(self._key(key), _encode(value))
        except Exception as exc:
            log.warning("redis cache set failed for %r: %s", key, exc)
            self._bump("errors")
            return False
        self._bump("sets")
        return True

    def delete(self, key: str) -> bool:
        try:
            deleted = bool(self._client.delete(self._key(key)))
        except Exception as exc:
            log.warning("redis cache delete failed for %r: %s", key, exc)
            self._bump("errors")
            return False
        if deleted:
            self._bump("deletes")
        return deleted

    def clear(self) -> None:
        """Delete only this app's cache keys (SCAN, never FLUSHDB)."""
        try:
            keys = list(self._client.scan_iter(match=f"{self.prefix}cache:*"))
            if keys:
                self._client.delete(*keys)
        except Exception as exc:
            log.warning("redis cache clear failed: %s", exc)
            self._bump("errors")

    def __contains__(self, key: str) -> bool:
        return self.get(key, _MISSING) is not _MISSING

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"backend": self.backend, **self._stats}


class LockHandle:
    """An acquired scheduler lock; release/extend only as token owner."""

    def __init__(self, adapter: Any, name: str, token: str,
                 ttl_seconds: float) -> None:
        self._adapter = adapter
        self.name = name
        self.token = token
        self.ttl_seconds = ttl_seconds
        self._released = False

    def release(self) -> bool:
        if self._released:
            return False
        self._released = True
        return self._adapter._release(self.name, self.token)

    def extend(self, ttl_seconds: float | None = None) -> bool:
        if self._released:
            return False
        return self._adapter._extend(
            self.name, self.token, ttl_seconds or self.ttl_seconds)

    def __enter__(self) -> "LockHandle":
        return self

    def __exit__(self, *exc: object) -> bool:
        self.release()
        return False


class _BaseSchedulerLock:
    backend = "memory"

    def acquire(self, name: str, ttl_seconds: float = 60.0,
                wait_seconds: float = 0.0,
                poll_seconds: float = 0.05) -> LockHandle | None:
        """Try to take lock ``name``; None if another holder owns it.

        ``wait_seconds`` > 0 polls until the lock frees or time runs out.
        """
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            token = uuid.uuid4().hex
            if self._try_acquire(name, token, ttl_seconds):
                log.debug("scheduler lock %r acquired (%s)", name, self.backend)
                return LockHandle(self, name, token, ttl_seconds)
            if time.monotonic() >= deadline:
                log.debug("scheduler lock %r busy (%s)", name, self.backend)
                return None
            time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))

    @contextmanager
    def locked(self, name: str, ttl_seconds: float = 60.0,
               wait_seconds: float = 0.0) -> Iterator[bool]:
        """``with lock.locked("nightly") as got: if got: ...``"""
        handle = self.acquire(name, ttl_seconds, wait_seconds)
        try:
            yield handle is not None
        finally:
            if handle is not None:
                handle.release()

    def _try_acquire(self, name: str, token: str, ttl_seconds: float) -> bool:
        raise NotImplementedError

    def _release(self, name: str, token: str) -> bool:
        raise NotImplementedError

    def _extend(self, name: str, token: str, ttl_seconds: float) -> bool:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        return {"backend": self.backend}


class InMemorySchedulerLock(_BaseSchedulerLock):
    """Single-process lock (default). Expired locks are stealable."""

    backend = "memory"

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._locks: dict[str, tuple[str, float]] = {}  # name -> (token, expiry)
        self._guard = threading.Lock()

    def _try_acquire(self, name: str, token: str, ttl_seconds: float) -> bool:
        now = self._clock()
        with self._guard:
            current = self._locks.get(name)
            if current is not None and current[1] > now:
                return False
            if current is not None:
                log.warning("scheduler lock %r expired; taking over", name)
            self._locks[name] = (token, now + ttl_seconds)
            return True

    def _release(self, name: str, token: str) -> bool:
        with self._guard:
            current = self._locks.get(name)
            if current is None or current[0] != token:
                log.warning("scheduler lock %r release by non-owner ignored", name)
                return False
            del self._locks[name]
            return True

    def _extend(self, name: str, token: str, ttl_seconds: float) -> bool:
        with self._guard:
            current = self._locks.get(name)
            if current is None or current[0] != token:
                return False
            self._locks[name] = (token, self._clock() + ttl_seconds)
            return True

    def stats(self) -> dict[str, Any]:
        with self._guard:
            return {"backend": self.backend, "held": sorted(self._locks)}


# Release/extend only if we still own the token (atomic via Lua).
_RELEASE_LUA = ("if redis.call('get', KEYS[1]) == ARGV[1] "
                "then return redis.call('del', KEYS[1]) else return 0 end")
_EXTEND_LUA = ("if redis.call('get', KEYS[1]) == ARGV[1] "
               "then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end")


class RedisSchedulerLock(_BaseSchedulerLock):
    """Multi-replica lock via ``SET key token NX PX ttl``."""

    backend = "redis"

    def __init__(self, url: str = "redis://localhost:6379/0", *,
                 client: Any = None, prefix: str = "ocientai:") -> None:
        if client is None:
            import redis  # lazy: optional dependency, only on this path

            client = redis.Redis.from_url(url, socket_connect_timeout=2,
                                          socket_timeout=5)
            client.ping()
        self._client = client
        self.prefix = prefix

    @property
    def client(self) -> Any:
        return self._client

    def _key(self, name: str) -> str:
        return f"{self.prefix}lock:{name}"

    def _try_acquire(self, name: str, token: str, ttl_seconds: float) -> bool:
        try:
            return bool(self._client.set(self._key(name), token, nx=True,
                                         px=max(1, int(ttl_seconds * 1000))))
        except Exception as exc:
            # Fail closed: without the lock, a second replica must not run
            # the same scheduled job concurrently.
            log.warning("redis lock acquire failed for %r: %s", name, exc)
            return False

    def _eval(self, script: str, name: str, token: str, *extra: Any) -> bool:
        try:
            return bool(self._client.eval(script, 1, self._key(name), token, *extra))
        except Exception as exc:
            log.warning("redis lock script failed for %r: %s", name, exc)
            return False

    def _release(self, name: str, token: str) -> bool:
        return self._eval(_RELEASE_LUA, name, token)

    def _extend(self, name: str, token: str, ttl_seconds: float) -> bool:
        return self._eval(_EXTEND_LUA, name, token,
                          max(1, int(ttl_seconds * 1000)))


def _scale_setting(config: Any, name: str, default: Any) -> Any:
    """Read ``[scale]`` from an AppConfig, a plain dict, or None."""
    if config is None:
        return default
    flag = getattr(config, "scale_flag", None)
    if callable(flag):
        return flag(name, default)
    if isinstance(config, dict):
        scale = config.get("scale", config)
        if isinstance(scale, dict):
            return scale.get(name, default)
    return getattr(config, name, default)


def _cache_kwargs(config, kwargs):
    """Entry + byte caps from [performance] config (small-instance
    defaults), explicit kwargs win."""
    out = {k: v for k, v in kwargs.items()
           if k in ("maxsize", "default_ttl_seconds", "max_bytes")}
    perf = getattr(config, "perf_flag", None)
    if callable(perf):
        out.setdefault("maxsize", int(perf("semantic_cache_max_entries", 256)))
        out.setdefault("max_bytes",
                       int(perf("semantic_cache_max_bytes", 8 * 1024 * 1024)))
    else:
        out.setdefault("max_bytes", 8 * 1024 * 1024)
    return out


def make_cache(config: Any = None, *, backend: str | None = None,
               redis_url: str | None = None, client: Any = None,
               strict: bool = False, **kwargs: Any) -> InMemoryCache | RedisCache:
    """Cache from config: memory unless ``cache_backend = "redis"``.

    Redis problems (package missing, server down) log a warning and
    fall back to in-memory unless ``strict=True`` (then they raise).
    """
    backend = (backend or _scale_setting(config, "cache_backend", "memory")
               or "memory").lower()
    if backend != "redis" and client is None:
        return InMemoryCache(**_cache_kwargs(config, kwargs))
    url = redis_url or env_get("REDIS_URL") \
        or _scale_setting(config, "redis_url", "redis://localhost:6379/0")
    try:
        cache = RedisCache(url, client=client,
                           default_ttl_seconds=kwargs.get("default_ttl_seconds"))
        log.info("distributed cache backend=redis")
        return cache
    except Exception as exc:
        if strict:
            raise
        log.warning("redis cache unavailable (%s); using in-memory cache", exc)
        return InMemoryCache(**_cache_kwargs(config, kwargs))


def make_scheduler_lock(config: Any = None, *, backend: str | None = None,
                        redis_url: str | None = None, client: Any = None,
                        cache: Any = None,
                        strict: bool = False) -> _BaseSchedulerLock:
    """Scheduler lock from config: memory unless ``scheduler_lock = "redis"``.

    Pass a RedisCache as ``cache`` to share its client/connection.
    """
    backend = (backend or _scale_setting(config, "scheduler_lock", "memory")
               or "memory").lower()
    if client is None and isinstance(cache, RedisCache):
        client, backend = cache.client, "redis"
    if backend != "redis" and client is None:
        return InMemorySchedulerLock()
    url = redis_url or env_get("REDIS_URL") \
        or _scale_setting(config, "redis_url", "redis://localhost:6379/0")
    try:
        lock = RedisSchedulerLock(url, client=client)
        log.info("scheduler lock backend=redis")
        return lock
    except Exception as exc:
        if strict:
            raise
        log.warning("redis scheduler lock unavailable (%s); "
                    "using in-memory lock (single-process only)", exc)
        return InMemorySchedulerLock()


def make_distributed(config: Any = None, **kwargs: Any) -> tuple[Any, _BaseSchedulerLock]:
    """``(cache, scheduler_lock)`` sharing one Redis client when enabled."""
    cache = make_cache(config, **{k: v for k, v in kwargs.items()
                                  if k in ("backend", "redis_url", "client",
                                           "strict", "maxsize", "max_bytes",
                                           "default_ttl_seconds")})
    lock_kwargs = {k: v for k, v in kwargs.items()
                   if k in ("redis_url", "strict")}
    # scheduler_lock has its own config flag; only reuse the cache's
    # client when that flag (or an explicit backend) asks for redis.
    lock_backend = _scale_setting(config, "scheduler_lock", "memory")
    if isinstance(cache, RedisCache) and str(lock_backend).lower() == "redis":
        lock_kwargs["cache"] = cache
    lock = make_scheduler_lock(config, **lock_kwargs)
    return cache, lock
