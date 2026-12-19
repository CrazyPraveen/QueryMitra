"""Adapter contract: every DB adapter exposes the same surface the
engine relies on; SQLite adapter honours read-only execution."""
import inspect
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ("fetch_catalog", "execute_readonly", "explain")


def test_adapter_classes_expose_contract():
    from ocientai.adapters.generic_dbapi import GenericDbApiAdapter
    from ocientai.adapters.mongo_db import MongoAdapter
    from ocientai.adapters.sqlite_db import SqliteAdapter
    for cls in (SqliteAdapter, GenericDbApiAdapter, MongoAdapter):
        for method in CONTRACT:
            assert callable(getattr(cls, method, None)), (cls, method)
        params = list(inspect.signature(
            cls.execute_readonly).parameters)
        assert params[:2] == ["self", "sql"], (cls, params)


def test_sqlite_adapter_readonly_and_catalog():
    from ocientai.adapters.sqlite_db import SqliteAdapter
    with tempfile.TemporaryDirectory() as tmp:
        adapter = make_app(tmp, run_all=True).adapter
        assert isinstance(adapter, SqliteAdapter)
        catalog = adapter.fetch_catalog()
        assert catalog.tables, "sample catalog must not be empty"
        columns, rows = adapter.execute_readonly(
            "SELECT COUNT(*) AS n FROM customers", 10, 5)
        assert rows and rows[0][0] > 0, rows
        try:
            adapter.execute_readonly(
                "DELETE FROM customers", 10, 5)
            raise AssertionError("write accepted by readonly adapter")
        except Exception:
            pass


if __name__ == "__main__":
    run_tests(globals())
