"""Generic DB-API 2.0 adapter: Ocient, Postgres, MySQL, IBM Db2, SQL Server.

Metadata comes from information_schema (columns, primary keys, foreign
keys); Ocient additionally reads its sys catalog for TimeKeys / Clustering
Keys when present. Profiling runs the same aggregate queries as the SQLite
reference adapter, with dialect-correct identifier quoting. Connection
details come from config/env only — never hardcoded, never logged.

Not live-tested against real servers (no connection available
in dev); covered by fake DB-API unit tests in tests/test_adapters.py.
"""
import importlib
import os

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


class GenericDbApiAdapter:
    def __init__(self, adapter: str, dsn_env: str = "OA_DB_DSN", database: str = "",
                 connect=None):
        adapter = ALIASES.get(adapter.lower(), adapter.lower())
        if adapter not in DRIVERS:
            raise ValueError(f"unsupported adapter: {adapter}")
        self.name = adapter
        self.dialect = DIALECTS[adapter]
        self.dsn_env = dsn_env
        self.database = database
        self._connect_override = connect  # injectable for tests

    # --- connection / quoting ---
    def _connect(self):
        if self._connect_override is not None:
            return self._connect_override()
        dsn = env_get_name(self.dsn_env)
        if not dsn:
            raise RuntimeError(f"set {self.dsn_env} to connect to {self.name} "
                               f"(install driver: pip install ocientai[{self.name}])")
        driver = importlib.import_module(DRIVERS[self.name])
        return driver.connect(dsn)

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
            cur.execute(
                "SELECT kcu.table_name, kcu.column_name, "
                "ccu.table_name, ccu.column_name "
                "FROM information_schema.key_column_usage kcu "
                "JOIN information_schema.constraint_column_usage ccu "
                "ON kcu.constraint_name = ccu.constraint_name "
                "JOIN information_schema.table_constraints tc "
                "ON tc.constraint_name = kcu.constraint_name "
                "WHERE tc.constraint_type = 'FOREIGN KEY'")
            return [Join(str(a), str(b), str(c), str(d), source="declared")
                    for a, b, c, d in cur.fetchall()
                    if catalog.table(str(a)) and catalog.table(str(c))]
        except Exception:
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
        except Exception:
            pass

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
    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int):
        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.dialect == "postgres" and timeout_seconds:
                try:
                    cur.execute(f"SET statement_timeout = {int(timeout_seconds) * 1000}")
                except Exception as exc:
                    log.debug('optional catalog extra unavailable: %s', exc)
            cur.execute(sql)
            columns = [d[0] for d in cur.description] if cur.description else []
            rows = [tuple(r) for r in cur.fetchmany(row_limit)]
            return columns, rows
        finally:
            conn.close()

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
            # bounded sample subquery: stats never full-scan a huge table
            # partition-aware: sample newest TimeKey partitions first
            inner = f"SELECT * FROM {quoted}" + (
                f" ORDER BY {self._q(partition_column)} DESC"
                if partition_column else "")
            source = (f"({self._limit(inner, int(sample_rows))}) oa_sample"
                      if sampled else quoted)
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
                except Exception:
                    continue  # e.g. persistent table/extension absent or no privilege
            return rows
        finally:
            conn.close()
