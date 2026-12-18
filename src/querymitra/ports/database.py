"""Database port: every adapter (Ocient, Postgres, SQLite, ...) implements this."""
from typing import Protocol

from querymitra.domain.catalog import Catalog


class DatabaseAdapter(Protocol):
    name: str
    dialect: str

    def fetch_catalog(self) -> Catalog:
        """Schemas, tables, views, columns, keys, indexes (+ Ocient extras)."""
        ...

    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int) -> tuple[list[str], list[tuple]]:
        """Run a validated read-only query; return (column names, rows)."""
        ...

    def profile_table(self, table: str, sample_rows: int) -> dict:
        """Row count + per-column distinct/null/min/max/samples."""
        ...
