"""Layer 13: multi-DB federation.

DuckDB ATTACH when duckdb is installed (Postgres/MySQL/SQLite files);
otherwise SQLite ATTACH federation for SQLite databases, which works with
zero dependencies. Read-only guardrails apply to federated queries too.
"""
import sqlite3

from ocientai.services import guardrails


class FederatedAdapter:
    name = "federated"
    dialect = "ansi"

    def __init__(self, sources: dict[str, str]):
        """sources: alias -> sqlite file path (or duckdb-attachable path/DSN)."""
        self.sources = sources
        self.backend = "sqlite"
        try:
            import duckdb  # optional extra
            self._duck = duckdb.connect(":memory:")
            for alias, path in sources.items():
                self._duck.execute(f"ATTACH '{path}' AS {alias} (READ_ONLY)")
            self.backend = "duckdb"
        except Exception:
            self._duck = None
            self._conn = sqlite3.connect(":memory:")
            for alias, path in sources.items():
                self._conn.execute(f"ATTACH DATABASE ? AS {alias}", (path,))

    def execute_readonly(self, sql: str, row_limit: int = 1000,
                         timeout_seconds: int = 30,
                         byte_limit: int | None = None):
        from ocientai.services.result_budget import fetch_bounded
        sql = guardrails.apply_limit(guardrails.validate_sql(sql), row_limit)
        cur = (self._duck if self.backend == "duckdb" else self._conn).execute(sql)
        cols = [d[0] for d in cur.description]
        return cols, fetch_bounded(cur, row_limit, byte_limit)

    def fetch_catalog(self):
        """Merged catalog across attached SQLite sources (alias.table)."""
        from ocientai.domain.catalog import Catalog, Column, Table
        tables = []
        if self.backend == "duckdb":
            rows = self._duck.execute(
                "SELECT database_name, schema_name, table_name "
                "FROM information_schema.tables").fetchall()
            return Catalog(database="federated", adapter="federated",
                           tables=[Table(name=r[2], schema=r[0]) for r in rows])
        for alias in self.sources:
            names = [r[0] for r in self._conn.execute(
                f"SELECT name FROM {alias}.sqlite_master WHERE type='table'")]
            for name in names:
                cols = [Column(name=r[1], data_type=r[2] or "",
                               is_primary_key=bool(r[5]))
                        for r in self._conn.execute(f"PRAGMA {alias}.table_info({name})")]
                tables.append(Table(name=name, schema=alias, columns=cols))
        return Catalog(database="federated", adapter="federated", tables=tables)
