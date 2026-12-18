"""Adapter factory: config/env selects the database; callers never branch."""
import os

from ocientai.adapters.generic_dbapi import GenericDbApiAdapter
from ocientai.adapters.mongo_db import MongoAdapter
from ocientai.adapters.sqlite_db import SqliteAdapter
from ocientai.core.util import env_get


def make_db_adapter(adapter: str, path: str | None = None):
    adapter = env_get("DB_ADAPTER", adapter).lower()
    if adapter in ("sqlite", "duckdb"):
        return SqliteAdapter(path or env_get("DB_PATH", "data/sample.db"))
    if adapter in ("mongodb", "mongo"):
        return MongoAdapter(database=env_get("DB_NAME", ""))
    # ocient | postgres | mysql | db2 | sqlserver (aliases normalised inside)
    return GenericDbApiAdapter(adapter, database=env_get("DB_NAME", ""))
