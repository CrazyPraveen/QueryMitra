"""Adapter factory: config/env selects the database; callers never branch."""
import os

from querymitra.adapters.generic_dbapi import GenericDbApiAdapter
from querymitra.adapters.sqlite_db import SqliteAdapter


def make_db_adapter(adapter: str, path: str | None = None):
    adapter = os.environ.get("QM_DB_ADAPTER", adapter)
    if adapter in ("sqlite", "duckdb"):
        return SqliteAdapter(path or os.environ.get("QM_DB_PATH", "data/sample.db"))
    return GenericDbApiAdapter(adapter, database=os.environ.get("QM_DB_NAME", ""))
