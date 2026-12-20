"""Connection pooling: reuse DB connections instead of connect-per-query.

Generic DB-API and SQLite adapters open a fresh connection per call; under
concurrent chat + parallel profiling that dominates latency and can exhaust
server connection limits. The pool hands out proxies whose close() returns
the connection to the pool (adapters already close() everywhere, so no
adapter code changes). Bounded size + acquire timeout = backpressure.
"""
import queue
import threading

from ocientai.core.logging_setup import get_logger
log = get_logger("pool")


class _PooledConnection:
    """Proxy: close() returns the connection to the pool, once."""

    def __init__(self, pool, conn):
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_returned", False)

    def close(self):
        if not self._returned:
            object.__setattr__(self, "_returned", True)
            self._pool._release(self._conn)

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ConnectionPool:
    def __init__(self, factory, size: int | None = None, timeout: float | None = None):
        from ocientai.services.tuning import tune
        if size is None:
            size = tune("adapters", "pool_size", 4)
        if timeout is None:
            timeout = tune("adapters", "pool_timeout_seconds", 10.0)
        self._factory = factory
        self.size = max(1, int(size))
        self.timeout = timeout
        self._idle: queue.Queue = queue.Queue(maxsize=self.size)
        self._created = 0
        self._lock = threading.Lock()
        self.stats = {"acquired": 0, "created": 0, "reused": 0, "timeouts": 0}

    def acquire(self):
        try:
            conn = self._idle.get_nowait()
            self.stats["reused"] += 1
        except queue.Empty:
            with self._lock:
                may_create = self._created < self.size
                if may_create:
                    self._created += 1
            if may_create:
                try:
                    conn = self._factory()
                except Exception:
                    with self._lock:
                        self._created -= 1
                    raise
                self.stats["created"] += 1
            else:
                try:
                    conn = self._idle.get(timeout=self.timeout)
                    self.stats["reused"] += 1
                except queue.Empty:
                    self.stats["timeouts"] += 1
                    raise TimeoutError(
                        f"connection pool exhausted ({self.size} connections, "
                        f"waited {self.timeout}s)") from None
        self.stats["acquired"] += 1
        return _PooledConnection(self, conn)

    def _release(self, conn):
        try:  # drop any open transaction so the next user starts clean
            conn.rollback()
        except Exception as exc:  # connection may already be closed/broken
            log.debug("pool rollback on release failed: %s", exc)
        try:
            self._idle.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            finally:
                with self._lock:
                    self._created -= 1

    def close_all(self):
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                return
            try:
                conn.close()
            except Exception as exc:
                log.debug("pool close_all failed: %s", exc)
            with self._lock:
                self._created -= 1


def pooled_adapter(adapter, size: int = 4, timeout: float = 10.0):
    """Wire an adapter's connection factory through a pool, in place.

    SQLite: _connect(readonly) -> pooled read-only connections.
    Generic DB-API: _connect() -> pooled connections.
    Others (Mongo): client already pools internally; returned unchanged.
    """
    if size <= 1 or getattr(adapter, "pool", None) is not None:
        return adapter
    name = getattr(adapter, "name", "")
    if name == "sqlite":
        if getattr(adapter, "path", "") == ":memory:":
            return adapter  # each connection would be a different database
        original = adapter._connect
        pool = ConnectionPool(lambda: original(True), size, timeout)
        adapter._connect = lambda readonly=True: pool.acquire()
    elif hasattr(adapter, "_connect"):
        # Factory must bypass the pool. _connect() delegates to
        # _connect_override when set (test fakes), so the raw factory is
        # that override, else the bound _connect itself. Never wire
        # _connect_override = pool.acquire with factory=_connect: then
        # acquire -> factory -> _connect -> override -> acquire recurses
        # until every slot is "created" and acquire times out
        # ("connection pool exhausted" on TiDB Run Metadata).
        override = getattr(adapter, "_connect_override", None)
        factory = override if override is not None else adapter._connect
        pool = ConnectionPool(factory, size, timeout)
        adapter._connect = pool.acquire
    else:
        return adapter  # e.g. Mongo: client pools internally, no _connect
    adapter.pool = pool
    log.info("connection pool enabled adapter=%s size=%d", name, size)
    return adapter
