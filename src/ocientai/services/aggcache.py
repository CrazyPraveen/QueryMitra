"""Materialised aggregate cache (config-gated, off by default).

Expensive aggregate queries (GROUP BY rollups over huge tables) can be
materialised once into a small cache table in the *source* database and
re-served until they expire or the underlying data fingerprint changes.
Because that needs DDL + write rights in the source DB, it is strictly
opt-in: ``[scale] aggregate_cache_enabled = true`` (explicit enable
flag). While disabled this class runs **no DDL and no writes** -- every
call computes directly via the caller's function, exactly as without
the cache. Any cache-table error (no DDL rights, dropped table, ...)
degrades the same way with a warning instead of failing the query.

The cache never executes caller SQL itself; ``compute`` does (through
the normal read-only adapter path, guardrails included). Keys hash the
normalised SQL + parameters + a caller-supplied data fingerprint
(e.g. catalog version or table fingerprint), so a refresh naturally
misses instead of serving stale aggregates.

Works on any DB-API 2.0 connection; verified against sqlite. Pass one
of: a connection, a zero-arg connection factory, or an adapter-like
object exposing ``_connect()`` (e.g. the sqlite/generic adapters --
note those connect read-only by default, so a writable connection is
required for the cache table itself).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ocientai.core.logging_setup import get_logger

log = get_logger("aggcache")

__all__ = ["MaterialisedAggregateCache", "AggCacheResult", "make_agg_cache",
           "normalise_sql"]

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_WS = re.compile(r"\s+")


def normalise_sql(sql: str) -> str:
    """Whitespace/semicolon-normalised SQL for cache-key purposes only.

    Case and literals are preserved (they can change semantics); this
    string is hashed, never executed.
    """
    return _WS.sub(" ", sql.strip()).rstrip(";").strip()


@dataclass(frozen=True)
class AggCacheResult:
    columns: list[str]
    rows: list[tuple]
    hit: bool          # True when served from the materialised table
    key: str = ""


class MaterialisedAggregateCache:
    """Materialised aggregate results in a cache table, when enabled."""

    def __init__(self, connection: Any = None, *, enabled: bool = False,
                 table: str = "ocientai_agg_cache",
                 ttl_seconds: float | None = 3600.0,
                 placeholder: str = "?",
                 clock: Callable[[], float] = time.time) -> None:
        if not _IDENT.match(table):
            raise ValueError(f"invalid cache table name: {table!r}")
        self.enabled = bool(enabled)
        self.table = table
        if placeholder not in ("?", "%s"):
            raise ValueError("placeholder must be '?' (sqlite/odbc) or '%s' (psycopg/pymysql)")
        self.placeholder = placeholder
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._connection = connection
        self._schema_ready = False
        self._degraded = False
        self._guard = threading.Lock()
        self._stats = {"hits": 0, "misses": 0, "puts": 0, "computes": 0,
                       "errors": 0, "disabled_bypasses": 0, "invalidations": 0}
        if not self.enabled:
            log.info("materialised aggregate cache disabled "
                     "(set [scale] aggregate_cache_enabled=true to enable)")

    # -- connection handling -------------------------------------------------
    def _open(self) -> tuple[Any, bool]:
        """(connection, owned?) from a connection / factory / adapter."""
        source = self._connection
        if source is None:
            raise RuntimeError("aggcache enabled but no connection supplied")
        # live DB-API connection first: sqlite3.Connection is itself
        # callable, so the factory check must not come before this
        if hasattr(source, "cursor") and hasattr(source, "execute"):
            return source, False  # caller owns it
        connect = getattr(source, "_connect", None)
        if callable(connect):
            return connect(), True
        if callable(source):
            return source(), True
        return source, False

    @staticmethod
    def _close(conn: Any, owned: bool) -> None:
        if owned:
            try:
                conn.close()
            except Exception as exc:
                log.debug("aggcache connection close failed: %s", exc)

    @staticmethod
    def _commit(conn: Any) -> None:
        commit = getattr(conn, "commit", None)
        if callable(commit):
            commit()

    # -- schema (DDL only when explicitly enabled) ---------------------------
    def ensure_schema(self) -> bool:
        """Create the cache table if enabled; a no-op (False) otherwise."""
        if not self.enabled or self._degraded:
            return False
        if self._schema_ready:
            return True
        with self._guard:
            if self._schema_ready:
                return True
            conn, owned = None, False
            try:
                conn, owned = self._open()
                cur = conn.cursor()
                cur.execute(
                    f"CREATE TABLE IF NOT EXISTS {self.table} ("
                    "cache_key TEXT PRIMARY KEY, fingerprint TEXT, "
                    "payload TEXT NOT NULL, row_count INTEGER, "
                    "created_at REAL NOT NULL, expires_at REAL)")
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {self.table}_expiry "
                    f"ON {self.table} (expires_at)")
                self._commit(conn)
                self._schema_ready = True
                log.info("materialised aggregate cache ready table=%s", self.table)
                return True
            except Exception as exc:
                self._degrade("schema creation", exc)
                return False
            finally:
                if conn is not None:
                    self._close(conn, owned)

    def _degrade(self, what: str, exc: Exception) -> None:
        self._degraded = True
        self._stats["errors"] += 1
        log.warning("aggcache %s failed (%s); falling back to direct "
                    "computation for this process", what, exc)

    # -- keys ------------------------------------------------------------------
    def cache_key(self, sql: str, fingerprint: str = "",
                  params: Sequence[Any] | None = None) -> str:
        raw = "\x1f".join([normalise_sql(sql), fingerprint or "",
                           json.dumps(list(params or []), default=str)])
        return hashlib.sha256(raw.encode()).hexdigest()

    # -- get / put ---------------------------------------------------------------
    def get(self, sql: str, fingerprint: str = "",
            params: Sequence[Any] | None = None) -> AggCacheResult | None:
        if not self.enabled or self._degraded:
            return None
        if not self.ensure_schema():
            return None
        key = self.cache_key(sql, fingerprint, params)
        conn, owned = None, False
        try:
            conn, owned = self._open()
            cur = conn.cursor()
            cur.execute(f"SELECT payload, expires_at FROM {self.table} "
                        f"WHERE cache_key = {self.placeholder}", (key,))
            row = cur.fetchone()
            if row is None:
                self._stats["misses"] += 1
                return None
            payload, expires_at = row[0], row[1]
            if expires_at is not None and expires_at <= self._clock():
                cur.execute(f"DELETE FROM {self.table} "
                            f"WHERE cache_key = {self.placeholder}", (key,))
                self._commit(conn)
                self._stats["misses"] += 1
                return None
            data = json.loads(payload)
            self._stats["hits"] += 1
            return AggCacheResult(
                columns=list(data["columns"]),
                rows=[tuple(r) for r in data["rows"]], hit=True, key=key)
        except Exception as exc:
            self._degrade("lookup", exc)
            return None
        finally:
            if conn is not None:
                self._close(conn, owned)

    def put(self, sql: str, columns: Sequence[str], rows: Sequence[Sequence[Any]],
            fingerprint: str = "", params: Sequence[Any] | None = None,
            ttl_seconds: float | None = None) -> bool:
        if not self.enabled or self._degraded:
            return False
        if not self.ensure_schema():
            return False
        key = self.cache_key(sql, fingerprint, params)
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        now = self._clock()
        payload = json.dumps(
            {"columns": list(columns),
             "rows": [list(r) for r in rows]}, default=str)
        conn, owned = None, False
        try:
            conn, owned = self._open()
            cur = conn.cursor()
            # portable upsert: delete-then-insert inside one commit
            cur.execute(f"DELETE FROM {self.table} WHERE cache_key = {self.placeholder}", (key,))
            ph = ", ".join([self.placeholder] * 6)
            cur.execute(
                f"INSERT INTO {self.table} (cache_key, fingerprint, payload, "
                f"row_count, created_at, expires_at) VALUES ({ph})",
                (key, fingerprint or "", payload, len(rows), now,
                 None if ttl is None else now + ttl))
            self._commit(conn)
            self._stats["puts"] += 1
            return True
        except Exception as exc:
            self._degrade("store", exc)
            return False
        finally:
            if conn is not None:
                self._close(conn, owned)

    # -- main entry point ---------------------------------------------------------
    def get_or_compute(
            self, sql: str,
            compute: Callable[[], tuple[Sequence[str], Sequence[Sequence[Any]]]],
            fingerprint: str = "", params: Sequence[Any] | None = None,
            ttl_seconds: float | None = None) -> AggCacheResult:
        """Serve the materialised aggregate, or compute + materialise it.

        Disabled/degraded caches simply call ``compute()`` -- the safe
        fallback is always the uncached behaviour.
        """
        if not self.enabled:
            self._stats["disabled_bypasses"] += 1
            columns, rows = compute()
            return AggCacheResult(list(columns), [tuple(r) for r in rows],
                                  hit=False,
                                  key=self.cache_key(sql, fingerprint, params))
        cached = self.get(sql, fingerprint, params)
        if cached is not None:
            return cached
        self._stats["computes"] += 1
        columns, rows = compute()
        rows = [tuple(r) for r in rows]
        self.put(sql, columns, rows, fingerprint, params, ttl_seconds)
        return AggCacheResult(list(columns), rows, hit=False,
                              key=self.cache_key(sql, fingerprint, params))

    # US-spelling alias
    materialize = get_or_compute
    materialise = get_or_compute

    def invalidate(self, fingerprint: str | None = None) -> int:
        """Drop entries for one fingerprint, or all when None. Returns count."""
        if not self.enabled or self._degraded or not self.ensure_schema():
            return 0
        conn, owned = None, False
        try:
            conn, owned = self._open()
            cur = conn.cursor()
            if fingerprint is None:
                cur.execute(f"DELETE FROM {self.table}")
            else:
                cur.execute(f"DELETE FROM {self.table} "
                            f"WHERE fingerprint = {self.placeholder}",
                            (fingerprint,))
            deleted = int(cur.rowcount or 0)
            self._commit(conn)
            self._stats["invalidations"] += deleted
            return deleted
        except Exception as exc:
            self._degrade("invalidate", exc)
            return 0
        finally:
            if conn is not None:
                self._close(conn, owned)

    def purge_expired(self) -> int:
        if not self.enabled or self._degraded or not self.ensure_schema():
            return 0
        conn, owned = None, False
        try:
            conn, owned = self._open()
            cur = conn.cursor()
            cur.execute(f"DELETE FROM {self.table} WHERE expires_at "
                        f"IS NOT NULL AND expires_at <= {self.placeholder}",
                        (self._clock(),))
            deleted = int(cur.rowcount or 0)
            self._commit(conn)
            return deleted
        except Exception as exc:
            self._degrade("purge_expired", exc)
            return 0
        finally:
            if conn is not None:
                self._close(conn, owned)

    def stats(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "degraded": self._degraded,
                "table": self.table, "schema_ready": self._schema_ready,
                **self._stats}


def make_agg_cache(config: Any, connection: Any = None) -> MaterialisedAggregateCache:
    """Build from ``[scale] aggregate_cache_enabled/_table`` (default off)."""
    flag = getattr(config, "scale_flag", None)
    if callable(flag):
        enabled = bool(flag("aggregate_cache_enabled", False))
        table = str(flag("aggregate_cache_table", "ocientai_agg_cache"))
        ttl = flag("aggregate_cache_ttl_seconds", 3600.0)
    elif isinstance(config, dict):
        scale = config.get("scale", config)
        enabled = bool(scale.get("aggregate_cache_enabled", False))
        table = str(scale.get("aggregate_cache_table", "ocientai_agg_cache"))
        ttl = scale.get("aggregate_cache_ttl_seconds", 3600.0)
    else:
        enabled, table, ttl = False, "ocientai_agg_cache", 3600.0
    return MaterialisedAggregateCache(
        connection, enabled=enabled, table=table,
        ttl_seconds=None if ttl is None else float(ttl))
