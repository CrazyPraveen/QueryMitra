"""Generic adapter tests with a fake DB-API connection (no live DB needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.adapters.generic_dbapi import GenericDbApiAdapter


class FakeCursor:
    def __init__(self, script):
        self.script = script          # list of (match, rows, description)
        self.rows, self.description, self.executed = [], None, []

    def execute(self, sql):
        self.executed.append(sql)
        for match, rows, description in self.script:
            if match in sql:
                self.rows, self.description = list(rows), description
                return
        raise Exception(f"no fake for: {sql}")

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchmany(self, n):
        return self.rows[:n]


class FakeConn:
    def __init__(self, script):
        self._cursor = FakeCursor(script)
        self.closed = False

    def cursor(self):
        return self._cursor

    def close(self):
        self.closed = True


def _adapter(name, script):
    conn = FakeConn(script)
    return GenericDbApiAdapter(name, connect=lambda: conn), conn


CATALOG_SCRIPT = [
    ("information_schema.columns ORDER BY", [
        ("public", "customers", "customer_id", "integer", "NO"),
        ("public", "customers", "city", "text", "YES"),
        ("public", "orders", "order_id", "integer", "NO"),
        ("public", "orders", "customer_id", "integer", "YES"),
        ("pg_catalog", "pg_class", "oid", "oid", "NO"),   # system schema: skipped
    ], None),
    ("PRIMARY KEY", [("customers", "customer_id"), ("orders", "order_id")], None),
    ("FOREIGN KEY", [("orders", "customer_id", "customers", "customer_id")], None),
    ("sys.timekeys", [("orders", "order_ts")], None),
    ("sys.clustering_keys", [("orders", "customer_id")], None),
]


def test_ocient_catalog_with_extras():
    adapter, conn = _adapter("ocient", CATALOG_SCRIPT)
    catalog = adapter.fetch_catalog()
    assert [t.name for t in catalog.tables] == ["customers", "orders"]
    orders = catalog.table("orders")
    assert orders.time_key == "order_ts"
    assert orders.clustering_key == ["customer_id"]
    assert catalog.table("customers").columns[0].is_primary_key is True
    assert catalog.joins[0].source == "declared"
    assert conn.closed is True


def test_postgres_execute_sets_timeout_and_limits_rows():
    script = [("SET statement_timeout", [], None),
              ("SELECT", [(1,), (2,), (3,)], [("n",)])]
    adapter, _conn = _adapter("postgres", script)
    columns, rows = adapter.execute_readonly("SELECT n FROM t", 2, 30)
    assert columns == ["n"] and rows == [(1,), (2,)]


def test_mysql_profile_quoting_and_shape():
    script = [("COUNT(*) FROM `orders`", [(100,)], None),
              ("COUNT(DISTINCT `status`)", [(4, 5, "a", "z")], None),
              ("SELECT DISTINCT `status`", [("completed",), ("pending",)], None),
              ("SELECT `status` FROM", [("completed",)], None)]
    adapter, _conn = _adapter("mysql", script)
    profile = adapter.profile_table("orders", 1000, columns=["status"])
    stats = profile["columns"]["status"]
    assert profile["row_count"] == 100
    assert stats["distinct_count"] == 4 and stats["null_pct"] == 5.0
    assert stats["distinct_values"] == ["completed", "pending"]


def test_missing_dsn_is_clear_error():
    adapter = GenericDbApiAdapter("ocient", dsn_env="QM_DB_DSN_NOT_SET_XYZ")
    try:
        adapter.fetch_catalog()
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "QM_DB_DSN_NOT_SET_XYZ" in str(exc)


if __name__ == "__main__":
    test_ocient_catalog_with_extras()
    test_postgres_execute_sets_timeout_and_limits_rows()
    test_mysql_profile_quoting_and_shape()
    test_missing_dsn_is_clear_error()
    print("adapter tests passed")
