"""Generic DB-API 2.0 adapter: Ocient, Postgres, MySQL, IBM Db2, SQL Server.

Metadata comes from information_schema (columns, primary keys, foreign
keys); Ocient additionally reads its sys catalog for TimeKeys / Clustering
Keys when present. Profiling runs the same aggregate queries as the SQLite
reference adapter, with dialect-correct identifier quoting. Connection
details come from config/env only — never hardcoded, never logged.

Not live-tested against real servers (no connection available
in dev); covered by fake DB-API unit tests in tests/test_adapters.py.

Prepared-statement / query-plan cache: repeated normalised SQL reuses
a cached entry. Where the driver exposes ``prepare()`` (cursor or
connection) the prepared handle is cached -- scoped to that connection,
since handles die with it -- and Postgres (psycopg) executions of a
previously-seen statement use ``prepare=True``. Drivers without either
still get plan-metadata caching (statement kind, tables, placeholders).
Every prepare failure degrades to plain ``cursor.execute`` with a log
line; the cache can never change query semantics or mask SQL errors.
Disable via ``prepared_cache_enabled=False`` or ``OA_PREPARED_CACHE=0``
(config: ``[scale] prepared_cache``).
"""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import threading
import time
from collections import OrderedDict
from urllib.parse import parse_qs, unquote, urlparse
from dataclasses import dataclass, field
from typing import Any

from ocientai.domain.catalog import Catalog, Column, Join, Table
from ocientai.core.logging_setup import get_logger
from ocientai.core.util import env_get, env_get_name
log = get_logger('adapter.generic')

DRIVERS = {"ocient": "pyocient", "postgres": "psycopg", "mysql": "pymysql",
           "db2": "ibm_db_dbi", "sqlserver": "pyodbc"}
ALIASES = {"mssql": "sqlserver", "sql_server": "sqlserver", "ibm_db2": "db2"}
DIALECTS = {"ocient": "ansi", "postgres": "postgres", "mysql": "mysql",
            "db2": "db2", "sqlserver": "tsql"}
SYSTEM_SCHEMAS = {"information_schema", "pg_catalog", "sys", "mysql",
                  "performance_schema", "syscat", "sysibm", "sysstat",
                  "sysibmadm", "systools", "guest", "db_owner"}

_WS = re.compile(r"\s+")
_TABLE_REF = re.compile(r"\b(?:from|join)\s+[\"`\[]?([A-Za-z_][\w.]*)", re.I)
_PLACEHOLDERS = (re.compile(r"\?"), re.compile(r"%s"),
                 re.compile(r"\$\d+"), re.compile(r":[A-Za-z_]\w*"))

_DEFAULT_CA = "/etc/ssl/certs/ca-certificates.crt"
_SSL_TRUE = {"1", "true", "yes", "required", "require", "verify_ca",
             "verify_identity", "preferred"}


def parse_mysql_dsn(dsn: str, driver: str = "pymysql") -> dict[str, Any]:
    """mysql://user:pass@host:port/db?ssl=true -> driver connect kwargs.

    pymysql/mysql-connector reject a URL string (unlike psycopg), and
    TiDB Cloud's public endpoint requires TLS, so ``ssl=true`` maps to
    a CA-verified TLS config per driver. Non-URL DSNs return {} so the
    caller can pass them through unchanged. Password is never logged.
    """
    if "://" not in dsn:
        return {}
    parsed = urlparse(dsn)
    if parsed.scheme.lower() not in ("mysql", "mysql2", "tidb", "mariadb"):
        return {}
    query = {k.lower(): v[0] for k, v in parse_qs(parsed.query).items()}
    kwargs: dict[str, Any] = {}
    if parsed.hostname:
        kwargs["host"] = parsed.hostname
    if parsed.port:
        kwargs["port"] = parsed.port
    if parsed.username:
        kwargs["user"] = unquote(parsed.username)
    if parsed.password:
        kwargs["password"] = unquote(parsed.password)
    database = unquote(parsed.path.lstrip("/"))
    if database:
        kwargs["database"] = database
    ssl_mode = str(query.get("ssl", query.get("ssl_mode", ""))).lower()
    ca = query.get("ssl_ca") or query.get("ssl-ca") or _DEFAULT_CA
    if ssl_mode in _SSL_TRUE:
        if driver == "mysql.connector":
            kwargs["ssl_ca"] = ca
            kwargs["ssl_disabled"] = False
            if ssl_mode == "verify_identity":
                kwargs["ssl_verify_identity"] = True
        else:  # pymysql
            kwargs["ssl"] = {"ca": ca}
    if query.get("charset"):
        kwargs["charset"] = query["charset"]
    # Bounded waits: a dead/unreachable endpoint must fail fast with a
    # classified error, not hang until the connection pool exhausts.
    def _timeout(name: str, default: int) -> int:
        value = query.get(name, "")
        return int(value) if value.isdigit() and int(value) > 0 else default
    if driver == "mysql.connector":
        kwargs["connection_timeout"] = _timeout("connect_timeout", 10)
    else:  # pymysql
        kwargs["connect_timeout"] = _timeout("connect_timeout", 10)
        kwargs["read_timeout"] = _timeout("read_timeout", 60)
        kwargs["write_timeout"] = _timeout("write_timeout", 60)
    return kwargs


def parse_postgres_dsn(dsn: str) -> dict[str, Any]:
    """postgres://user:pass@host:port/db?ssl=true -> psycopg kwargs.

    psycopg accepts a URI natively, but parsing gives the same bounded
    connect_timeout and ssl=true -> sslmode=require handling as MySQL,
    and lets the adapter learn the database name for the catalog.
    Non-URL DSNs return {} so the caller passes them through unchanged.
    """
    if "://" not in dsn:
        return {}
    parsed = urlparse(dsn)
    if parsed.scheme.lower() not in ("postgres", "postgresql"):
        return {}
    query = {k.lower(): v[0] for k, v in parse_qs(parsed.query).items()}
    kwargs: dict[str, Any] = {}
    if parsed.hostname:
        kwargs["host"] = parsed.hostname
    if parsed.port:
        kwargs["port"] = parsed.port
    if parsed.username:
        kwargs["user"] = unquote(parsed.username)
    if parsed.password:
        kwargs["password"] = unquote(parsed.password)
    database = unquote(parsed.path.lstrip("/"))
    if database:
        kwargs["dbname"] = database
    ssl_mode = str(query.get("ssl", query.get("sslmode", ""))).lower()
    if ssl_mode in _SSL_TRUE:
        kwargs["sslmode"] = "require" if ssl_mode in (
            "1", "true", "yes", "preferred") else ssl_mode
    elif ssl_mode:
        kwargs["sslmode"] = ssl_mode
    timeout = query.get("connect_timeout", "")
    kwargs["connect_timeout"] = (
        int(timeout) if timeout.isdigit() and int(timeout) > 0 else 10)
    return kwargs


def normalize_sql(sql: str) -> str:
    """Cache-key normalisation: collapse whitespace, drop trailing ';'.

    Case/literals preserved -- the normalised form is a key (and the
    text handed to ``prepare()``), never a semantic rewrite.
    """
    return _WS.sub(" ", sql.strip()).rstrip(";").strip()


def plan_metadata(sql: str) -> dict[str, Any]:
    """Cheap static plan facts cached alongside a prepared handle."""
    normalized = normalize_sql(sql)
    head = normalized.lstrip("(").split(None, 1)
    return {
        "kind": head[0].upper() if head else "",
        "tables": sorted({t.lower() for t in _TABLE_REF.findall(normalized)}),
        "placeholders": sum(len(p.findall(normalized)) for p in _PLACEHOLDERS),
        "length": len(normalized),
        "hash": hashlib.sha256(normalized.encode()).hexdigest()[:16],
    }


@dataclass
class PreparedEntry:
    key: str
    sql: str                                   # normalised SQL
    plan: dict[str, Any] = field(default_factory=dict)
    handle: Any = None                         # driver prepared handle, if any
    connection_id: int | None = None           # handle is valid only here
    prepare_supported: bool | None = None      # None = driver offers no prepare
    hits: int = 0
    created_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    metadata_counted: bool = False


class PreparedStatementCache:
    """LRU cache: normalised SQL -> prepared handle / plan metadata."""

    def __init__(self, maxsize: int = 128, enabled: bool = True) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self.maxsize = maxsize
        self.enabled = bool(enabled)
        self._entries: OrderedDict[str, PreparedEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "prepares": 0,
                       "prepare_failures": 0, "metadata_only": 0,
                       "stale_handles": 0}

    @staticmethod
    def _key(normalized: str) -> str:
        return hashlib.sha256(normalized.encode()).hexdigest()

    def get_or_prepare(self, sql: str, conn: Any = None,
                       cursor: Any = None) -> PreparedEntry | None:
        """Cached entry for ``sql`` (preparing on this connection if able).

        Returns None when disabled. Never raises for prepare problems:
        the entry simply falls back to plan-metadata-only.
        """
        if not self.enabled:
            return None
        normalized = normalize_sql(sql)
        key = self._key(normalized)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                entry.hits += 1
                entry.last_used_at = time.monotonic()
                self._stats["hits"] += 1
            else:
                entry = PreparedEntry(key=key, sql=normalized,
                                      plan=plan_metadata(normalized))
                self._entries[key] = entry
                self._stats["misses"] += 1
                while len(self._entries) > self.maxsize:
                    _, evicted = self._entries.popitem(last=False)
                    self._stats["evictions"] += 1
                    self._close_handle(evicted)
            self._ensure_handle(entry, conn, cursor)
            return entry

    def _ensure_handle(self, entry: PreparedEntry, conn: Any,
                       cursor: Any) -> None:
        """Attach a prepared handle for this connection when supported."""
        if conn is None and cursor is None:
            return
        conn_id = id(conn) if conn is not None else None
        if entry.handle is not None and entry.connection_id == conn_id:
            return  # live handle on this very connection
        if entry.handle is not None:  # prepared on a now-dead connection
            log.debug("prepared handle for %s is stale (new connection); "
                      "re-preparing", entry.plan.get("hash"))
            self._stats["stale_handles"] += 1
            entry.handle = None
            entry.connection_id = None
            entry.prepare_supported = None
        if entry.prepare_supported is False:
            return  # known metadata-only; do not retry every execution
        prepare = None
        for owner in (cursor, conn):
            candidate = getattr(owner, "prepare", None) if owner is not None else None
            if callable(candidate):
                prepare = candidate
                break
        if prepare is None:
            entry.prepare_supported = None  # e.g. pymysql/pyodbc: metadata only
            if not entry.metadata_counted:
                entry.metadata_counted = True
                self._stats["metadata_only"] += 1
            return
        try:
            handle = prepare(entry.sql)
        except Exception as exc:
            # Invalid SQL also lands here; plain execute() will surface
            # the real error, so only log and mark metadata-only.
            log.debug("prepare() failed for %s (%s); metadata-only entry",
                      entry.plan.get("hash"), exc)
            entry.prepare_supported = False
            self._stats["prepare_failures"] += 1
            return
        entry.handle = handle
        entry.connection_id = conn_id
        entry.prepare_supported = True
        self._stats["prepares"] += 1

    @staticmethod
    def _close_handle(entry: PreparedEntry) -> None:
        close = getattr(entry.handle, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                log.debug("prepared handle close failed: %s", exc)
        entry.handle = None
        entry.connection_id = None

    def clear(self) -> None:
        with self._lock:
            for entry in self._entries.values():
                self._close_handle(entry)
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            return {"enabled": self.enabled, "size": len(self._entries),
                    "maxsize": self.maxsize,
                    "hit_rate": round(self._stats["hits"] / total, 4) if total else 0.0,
                    **self._stats}


class GenericDbApiAdapter:
    def __init__(self, adapter: str, dsn_env: str = "OA_DB_DSN", database: str = "",
                 connect=None, prepared_cache_enabled: bool | None = None,
                 prepared_cache_size: int = 128):
        adapter = ALIASES.get(adapter.lower(), adapter.lower())
        if adapter not in DRIVERS:
            raise ValueError(f"unsupported adapter: {adapter}")
        self.name = adapter
        self.dialect = DIALECTS[adapter]
        self.dsn_env = dsn_env
        self.database = database
        self._connect_override = connect  # injectable for tests
        if prepared_cache_enabled is None:  # [scale] prepared_cache / env
            prepared_cache_enabled = str(
                env_get("PREPARED_CACHE", "1")).lower() not in (
                    "0", "false", "no", "off")
        self.prepared_cache = PreparedStatementCache(
            maxsize=prepared_cache_size, enabled=prepared_cache_enabled)

    def prepared_cache_stats(self) -> dict[str, Any]:
        return self.prepared_cache.stats()

    def clear_prepared_cache(self) -> None:
        self.prepared_cache.clear()

    # --- connection / quoting ---
    def _connect(self):
        if self._connect_override is not None:
            return self._connect_override()
        dsn = env_get_name(self.dsn_env)
        if not dsn:
            from ocientai.core.errors import AdapterError
            raise AdapterError(
                f"set {self.dsn_env} to connect to {self.name} "
                f"(install driver: pip install ocientai[{self.name}]); "
                "use a read-only user. Run `ocientai preflight` to diagnose.")
        try:
            try:
                driver = importlib.import_module(DRIVERS[self.name])
                driver_name = DRIVERS[self.name]
            except ImportError:
                if self.name != "mysql":
                    raise
                driver = importlib.import_module("mysql.connector")
                driver_name = "mysql.connector"
            if self.name == "mysql":
                kwargs = parse_mysql_dsn(dsn, driver_name)
                if kwargs:
                    if kwargs.get("database") and not self.database:
                        self.database = kwargs["database"]
                    return driver.connect(**kwargs)
            if self.name == "postgres":
                kwargs = parse_postgres_dsn(dsn)
                if kwargs:
                    if kwargs.get("dbname") and not self.database:
                        self.database = kwargs["dbname"]
                    return driver.connect(**kwargs)
            return driver.connect(dsn)
        except Exception as exc:
            from ocientai.core.errors import AdapterError
            from ocientai.services.preflight import classify_connection_error
            err = classify_connection_error(exc, self.name)
            raise AdapterError(
                f"{self.name} connection failed [{err['category']}]: "
                f"{err['message']} Fix: {err['fix']} "
                f"(driver said: {err['detail']})") from exc

    def _q(self, identifier: str) -> str:
        if self.dialect == "mysql":
            return "`" + identifier.replace("`", "``") + "`"
        if self.dialect == "tsql":            # SQL Server bracket quoting
            return "[" + identifier.replace("]", "]]") + "]"
        return '"' + identifier.replace('"', '""') + '"'   # ANSI / Db2 / Postgres

    def _limit(self, sql: str, n: int) -> str:
        """Dialect row-cap for profiling queries: TOP / FETCH FIRST / LIMIT."""
        if self.dialect == "tsql":
            return sql.replace("SELECT ", f"SELECT TOP {int(n)} ", 1)
        if self.dialect == "db2":
            return f"{sql} FETCH FIRST {int(n)} ROWS ONLY"
        return f"{sql} LIMIT {int(n)}"

    # --- catalog ---
    def fetch_catalog(self) -> Catalog:
        conn = self._connect()
        try:
            cur = conn.cursor()
            catalog = Catalog(database=self.database, adapter=self.name)
            if self.name == "db2":
                # Db2 catalog lives in SYSCAT, not information_schema
                cur.execute(
                    "SELECT TRIM(tabschema), TRIM(tabname), TRIM(colname), "
                    "TRIM(typename), nulls FROM syscat.columns "
                    "WHERE tabschema NOT LIKE 'SYS%' "
                    "ORDER BY tabschema, tabname, colno")
            else:
                cur.execute(
                    "SELECT table_schema, table_name, column_name, data_type, is_nullable "
                    "FROM information_schema.columns "
                    "ORDER BY table_schema, table_name, ordinal_position")
            tables: dict[tuple, Table] = {}
            for schema, tname, cname, dtype, nullable in cur.fetchall():
                if str(schema).lower() in SYSTEM_SCHEMAS:
                    continue
                if (self.name == "mysql" and self.database
                        and str(schema) != self.database):
                    continue  # MySQL: schema == database (e.g. TiDB `test`)
                table = tables.setdefault((schema, tname),
                                          Table(name=tname, schema=schema))
                table.columns.append(Column(
                    name=cname, data_type=str(dtype),
                    nullable=str(nullable).upper() in ("YES", "TRUE", "1")))
            catalog.tables = list(tables.values())
            self._primary_keys(cur, catalog)
            catalog.joins = self._foreign_keys(cur, catalog)
            self._indexes(cur, catalog)
            if self.name == "ocient":
                self._ocient_extras(cur, catalog)
            return catalog
        finally:
            conn.close()

    def _primary_keys(self, cur, catalog: Catalog) -> None:
        try:
            if self.name == "db2":
                cur.execute(
                    "SELECT TRIM(k.tabname), TRIM(k.colname) FROM syscat.keycoluse k "
                    "JOIN syscat.tabconst c ON k.constname = c.constname "
                    "AND k.tabschema = c.tabschema WHERE c.type = 'P'")
            else:
                cur.execute(
                    "SELECT tc.table_name, kcu.column_name "
                    "FROM information_schema.table_constraints tc "
                    "JOIN information_schema.key_column_usage kcu "
                    "ON tc.constraint_name = kcu.constraint_name "
                    "AND tc.table_schema = kcu.table_schema "
                    "AND tc.table_name = kcu.table_name "
                    "WHERE tc.constraint_type = 'PRIMARY KEY'")
            for tname, cname in cur.fetchall():
                table = catalog.table(str(tname))
                if table:
                    for col in table.columns:
                        if col.name == cname:
                            col.is_primary_key = True
                            col.nullable = False
        except Exception as exc:
            log.warning('PK fetch failed, continuing without: %s', exc)

    def _foreign_keys(self, cur, catalog: Catalog) -> list[Join]:
        try:
            if self.name == "db2":
                cur.execute(
                    "SELECT TRIM(k.tabname), TRIM(k.colname), "
                    "TRIM(r.reftabname), TRIM(rk.colname) "
                    "FROM syscat.references r "
                    "JOIN syscat.keycoluse k ON k.constname = r.constname "
                    "JOIN syscat.keycoluse rk ON rk.constname = r.refkeyname "
                    "AND rk.colseq = k.colseq")
                return [Join(str(a), str(b), str(c), str(d), source="declared")
                        for a, b, c, d in cur.fetchall()
                        if catalog.table(str(a)) and catalog.table(str(c))]
            if self.name == "mysql":
                # MySQL/TiDB has no constraint_column_usage view; the
                # referenced table/column live on key_column_usage
                # itself (referenced_table_name is NULL for PK/unique
                # rows). The ANSI join below fails there (1064/1146).
                schema = ""
                if self.database:
                    schema = ("AND table_schema = '"
                              + self.database.replace("'", "''") + "' ")
                cur.execute(
                    "SELECT table_name, column_name, "
                    "referenced_table_name, referenced_column_name "
                    "FROM information_schema.key_column_usage "
                    "WHERE referenced_table_name IS NOT NULL "
                    "AND referenced_column_name IS NOT NULL "
                    + schema
                    + "ORDER BY table_name, constraint_name, "
                      "ordinal_position")
            else:
                cur.execute(
                    "SELECT kcu.table_name, kcu.column_name, "
                    "ccu.table_name, ccu.column_name "
                    "FROM information_schema.key_column_usage kcu "
                    "JOIN information_schema.constraint_column_usage ccu "
                    "ON kcu.constraint_name = ccu.constraint_name "
                    "JOIN information_schema.table_constraints tc "
                    "ON tc.constraint_name = kcu.constraint_name "
                    "AND tc.table_schema = kcu.table_schema "
                    "AND tc.table_name = kcu.table_name "
                    "WHERE tc.constraint_type = 'FOREIGN KEY'")
            return [Join(str(a), str(b), str(c), str(d), source="declared")
                    for a, b, c, d in cur.fetchall()
                    if catalog.table(str(a)) and catalog.table(str(c))]
        except Exception as exc:
            log.warning('FK fetch failed, continuing without joins: %s', exc)
            return []

    def _indexes(self, cur, catalog: Catalog) -> None:
        """Best-effort index list (Db2 SYSCAT / SQL Server sys.indexes)."""
        queries = {
            "db2": "SELECT TRIM(tabname), TRIM(indname), TRIM(colnames) "
                   "FROM syscat.indexes WHERE tabschema NOT LIKE 'SYS%'",
            "sqlserver": "SELECT t.name, i.name, c.name FROM sys.indexes i "
                         "JOIN sys.tables t ON i.object_id = t.object_id "
                         "JOIN sys.index_columns ic ON ic.object_id = i.object_id "
                         "AND ic.index_id = i.index_id "
                         "JOIN sys.columns c ON c.object_id = ic.object_id "
                         "AND c.column_id = ic.column_id WHERE i.name IS NOT NULL",
        }
        if self.name not in queries:
            return
        try:
            cur.execute(queries[self.name])
            for tname, iname, cols in cur.fetchall():
                table = catalog.table(str(tname))
                if table:
                    table.indexes.append({"name": str(iname), "columns": str(cols)})
        except Exception as exc:
            log.debug('index fetch unavailable: %s', exc)

    def _ocient_extras(self, cur, catalog: Catalog) -> None:
        """Best-effort: TimeKey / Clustering Key from the sys catalog."""
        for query, apply in (
            ("SELECT table_name, column_name FROM sys.timekeys",
             lambda t, v: setattr(t, "time_key", v)),
            ("SELECT table_name, column_name FROM sys.clustering_keys",
             lambda t, v: t.clustering_key.append(v)),
        ):
            try:
                cur.execute(query)
                for tname, cname in cur.fetchall():
                    table = catalog.table(str(tname))
                    if table:
                        apply(table, str(cname))
            except Exception as exc:
                log.debug('Ocient extras unavailable: %s', exc)

    # --- execution / profiling ---
    def _execute_cached(self, cur, conn, sql: str) -> None:
        """Execute via the prepared/plan cache, plain execute as fallback."""
        entry = self.prepared_cache.get_or_prepare(sql, conn=conn, cursor=cur)
        # psycopg prepares server-side with prepare=True; only worth it
        # for a statement seen before (entry.hits >= 1), and only when
        # no driver handle already covers preparation.
        if (self.dialect == "postgres" and entry is not None
                and entry.hits >= 1 and entry.handle is None
                and entry.prepare_supported is not False):
            try:
                cur.execute(sql, prepare=True)
                entry.prepare_supported = True
                return
            except (TypeError, AttributeError) as exc:
                log.debug("prepare=True unsupported by driver (%s); "
                          "plain execute", exc)
                entry.prepare_supported = False
            except Exception as exc:
                if "prepare" not in str(exc).lower():
                    raise  # real SQL/server error: do not retry/mask it
                log.warning("server-side prepare failed (%s); plain execute", exc)
                entry.prepare_supported = False
        cur.execute(sql)

    def _streaming_cursor(self, conn):
        """Server-side/unbuffered cursor where the driver offers one,
        so a huge result is never buffered whole in Python (pymysql's
        default cursor buffers everything on execute()). Falls back
        to a plain cursor; row+byte budgets still bound collection."""
        try:
            if self.name == "mysql":
                try:
                    from pymysql.cursors import SSCursor
                    return conn.cursor(SSCursor)
                except Exception:
                    return conn.cursor(buffered=False)  # mysql.connector
            if self.name == "postgres":
                return conn.cursor(name="ocientai_stream")
        except Exception as exc:
            log.debug("streaming cursor unavailable (%s); plain cursor", exc)
        return conn.cursor()

    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int,
                         byte_limit: int | None = None):
        from ocientai.services.result_budget import fetch_bounded
        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.dialect == "postgres" and timeout_seconds:
                try:
                    cur.execute(f"SET statement_timeout = {int(timeout_seconds) * 1000}")
                except Exception as exc:
                    log.debug('optional catalog extra unavailable: %s', exc)
            cur.close() if hasattr(cur, "close") else None
            cur = self._streaming_cursor(conn)
            self._execute_cached(cur, conn, sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            rows = fetch_bounded(cur, row_limit, byte_limit)
            return columns, rows
        finally:
            try:
                cur.close()  # discard unread rows; pooled conn stays clean
            except Exception:
                pass
            conn.close()

    def stream_readonly(self, sql: str, row_limit: int, timeout_seconds: int,
                        byte_limit: int | None = None):
        """Context manager yielding (columns, row iterator) under
        row+byte budgets; rows are never materialised as a list."""
        from contextlib import contextmanager
        from ocientai.services.result_budget import row_bytes

        @contextmanager
        def _cm():
            conn = self._connect()
            try:
                cur = self._streaming_cursor(conn)
                self._execute_cached(cur, conn, sql)
                columns = [d[0] for d in cur.description] if cur.description else []

                def gen():
                    sent, total = 0, 0
                    while sent < max(0, int(row_limit)):
                        batch = cur.fetchmany(min(500, row_limit - sent))
                        if not batch:
                            return
                        for row in batch:
                            size = row_bytes(row)
                            if sent and byte_limit and total + size > byte_limit:
                                return
                            total += size
                            sent += 1
                            yield tuple(row)
                yield columns, gen()
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
                conn.close()
        return _cm()

    # approximate row counts from catalog statistics (no table scan)
    _APPROX_COUNT = {
        "postgres": "SELECT reltuples::bigint FROM pg_class WHERE relname = '{t}'",
        "mysql": "SELECT table_rows FROM information_schema.tables "
                 "WHERE table_name = '{t}'",
        "sqlserver": "SELECT SUM(p.rows) FROM sys.partitions p "
                     "JOIN sys.tables t ON p.object_id = t.object_id "
                     "WHERE t.name = '{t}' AND p.index_id IN (0, 1)",
        "db2": "SELECT CARD FROM syscat.tables WHERE TRIM(tabname) = '{t}'",
    }

    def approx_row_count(self, table: str):
        query = self._APPROX_COUNT.get(self.name)
        if not query:
            return None  # Ocient: fall back to exact COUNT(*) / fingerprint
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(query.format(t=table.replace("'", "''")))
            row = cur.fetchone()
            return int(row[0]) if row and row[0] is not None and row[0] >= 0 else None
        except Exception as exc:
            log.debug("approx count unavailable: %s", exc)
            return None
        finally:
            conn.close()

    def table_fingerprint(self, table: str, key_column: str = "") -> dict:
        """Change signal: approx/exact count + MAX(TimeKey) pushdown."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            total = self.approx_row_count(table)
            if total is None:
                cur.execute(f"SELECT COUNT(*) FROM {self._q(table)}")
                total = cur.fetchone()[0]
            marker = None
            if key_column:
                cur.execute(f"SELECT MAX({self._q(key_column)}) "
                            f"FROM {self._q(table)}")
                marker = cur.fetchone()[0]
            return {"row_count": total, "max_key": marker}
        finally:
            conn.close()

    def _profile_source(self, quoted, sampled, sample_rows,
                        partition_column):
        # Bounded stratified sample: half newest + half oldest
        # partitions. Newest-only skews distinct values when values
        # correlate with time (1M-row test finding); stats never
        # full-scan a huge table.
        if sampled and partition_column:
            half = max(1, int(sample_rows) // 2)
            newest = self._limit(
                f"SELECT * FROM {quoted} ORDER BY "
                f"{self._q(partition_column)} DESC", half)
            oldest = self._limit(
                f"SELECT * FROM {quoted} ORDER BY "
                f"{self._q(partition_column)} ASC", half)
            # MySQL (1248) requires an alias for EVERY derived table,
            # including the inner newest/oldest branches.
            source = (f"(SELECT * FROM ({newest}) oa_newest UNION ALL "
                      f"SELECT * FROM ({oldest}) oa_oldest) oa_sample")
        elif sampled:
            source = (f"({self._limit(f'SELECT * FROM {quoted}', int(sample_rows))})"
                      " oa_sample")
        else:
            source = quoted
        return source

    def profile_table(self, table: str, sample_rows: int,
                      columns: list[str] | None = None,
                      partition_column: str = "") -> dict:
        """Same profile shape as the SQLite reference adapter."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            quoted = self._q(table)
            cur.execute(f"SELECT COUNT(*) FROM {quoted}")
            total = cur.fetchone()[0]
            if columns is None:
                if self.name == "db2":
                    cur.execute("SELECT TRIM(colname) FROM syscat.columns "
                                f"WHERE TRIM(tabname) = '{table}' ORDER BY colno")
                else:
                    cur.execute(
                        "SELECT column_name FROM information_schema.columns "
                        f"WHERE table_name = '{table}' ORDER BY ordinal_position")
                columns = [r[0] for r in cur.fetchall()]
            sampled = bool(sample_rows and total and total > sample_rows)
            sample_n = min(total, sample_rows) if sampled else total
            source = self._profile_source(quoted, sampled,
                                          sample_rows,
                                          partition_column)
            profile = {"row_count": total, "sampled": sampled,
                       "sample_size": sample_n, "columns": {}}
            for col in columns:
                qc = self._q(col)
                cur.execute(
                    f"SELECT COUNT(DISTINCT {qc}), "
                    f"SUM(CASE WHEN {qc} IS NULL THEN 1 ELSE 0 END), "
                    f"MIN({qc}), MAX({qc}) FROM {source}")
                distinct, nulls, mn, mx = cur.fetchone()
                cur.execute(self._limit(
                    f"SELECT DISTINCT {qc} FROM {source} WHERE {qc} IS NOT NULL", 500))
                values = [r[0] for r in cur.fetchall()]
                cur.execute(self._limit(
                    f"SELECT {qc} FROM {source} WHERE {qc} IS NOT NULL", 5))
                samples = [r[0] for r in cur.fetchall()]
                est = distinct
                if sampled and distinct is not None and sample_n and distinct > 100:
                    est = min(total, round(distinct * total / sample_n))
                profile["columns"][col] = {
                    "distinct_count": est, "distinct_approx": sampled,
                    "null_pct": round(100.0 * (nulls or 0) / sample_n, 2) if sample_n else 0.0,
                    "min_value": mn, "max_value": mx,
                    "distinct_values": values, "sample_values": samples}
            return profile
        finally:
            conn.close()


    def explain(self, sql: str) -> str:
        """Best-effort EXPLAIN for the cost gate; raises if unsupported."""
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(f"EXPLAIN {sql}")
            return "\n".join(str(r) for r in cur.fetchall())
        finally:
            conn.close()

    # --- completed-query history (few-shot mining source) ---
    def fetch_query_history(self, limit: int = 500, source: str = "auto") -> list[dict]:
        """Recent completed SQL. Ocient: sys.completed_queries (+persistent);
        the sql column is lowercase and visibility depends on the user's role
        (own queries, or all with VIEW QUERIES). Postgres: pg_stat_statements
        when installed. Other adapters: no history source -> []."""
        if source == "none":
            return []
        queries = []
        if self.name == "ocient" and source in ("auto", "ocient"):
            queries = [
                f"SELECT sql FROM sys.completed_queries LIMIT {int(limit)}",
                f"SELECT sql FROM sys.completed_queries_persistent LIMIT {int(limit)}",
            ]
        elif self.name == "postgres" and source in ("auto", "pg_stat_statements"):
            queries = ["SELECT query AS sql, calls FROM pg_stat_statements "
                       f"ORDER BY calls DESC LIMIT {int(limit)}"]
        elif source == "pg_stat_statements" and self.name == "postgres":
            queries = ["SELECT query AS sql, calls FROM pg_stat_statements "
                       f"ORDER BY calls DESC LIMIT {int(limit)}"]
        if not queries:
            return []
        conn = self._connect()
        rows = []
        try:
            cur = conn.cursor()
            for query in queries:
                try:
                    cur.execute(query)
                    cols = [d[0].lower() for d in cur.description] if cur.description else []
                    for row in cur.fetchall():
                        record = dict(zip(cols, row)) if cols else {"sql": row[0]}
                        if record.get("sql"):
                            rows.append(record)
                except Exception as exc:
                    # e.g. persistent table/extension absent or no privilege
                    log.debug('query-history source unavailable: %s', exc)
                    continue
            return rows
        finally:
            conn.close()
