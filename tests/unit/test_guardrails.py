import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, raises, run_tests, sample_catalog
from ocientai.domain.catalog import Catalog, Column, Table
from ocientai.services import guardrails as g


def test_validate_sql_accepts_readonly():
    assert g.validate_sql("SELECT * FROM orders") == "SELECT * FROM orders"
    assert g.validate_sql("  select 1;  ") == "select 1"
    assert g.validate_sql("(SELECT 1)") == "(SELECT 1)"
    assert g.validate_sql("WITH x AS (SELECT 1) SELECT * FROM x").startswith("WITH")
    # forbidden words inside string literals are data, not keywords
    assert g.validate_sql("SELECT * FROM t WHERE note = 'delete me'").count("delete") == 1


def test_validate_sql_rejects_writes_and_multi_statement():
    for sql in ("", "   ", "DELETE FROM orders", "INSERT INTO t VALUES (1)",
                "UPDATE t SET x=1", "DROP TABLE t", "SELECT 1; SELECT 2",
                "SELECT 1; DROP TABLE t", "PRAGMA table_info(t)",
                "SELECT * FROM t; ", "CREATE TABLE t (x INT)",
                "WITH x AS (DELETE FROM t) SELECT 1",
                "SELECT * FROM t UNION SELECT * FROM u; DELETE FROM t",
                "GRANT SELECT ON t TO x", "ATTACH 'x.db' AS x"):
        # note: trailing-semicolon-only is stripped and valid; exclude it
        if sql == "SELECT * FROM t; ":
            assert g.validate_sql(sql) == "SELECT * FROM t"
            continue
        with raises(ValueError):
            g.validate_sql(sql)


def test_apply_limit_per_dialect():
    assert g.apply_limit("SELECT * FROM t", 10) == "SELECT * FROM t LIMIT 10"
    assert g.apply_limit("SELECT * FROM t LIMIT 5", 10) == "SELECT * FROM t LIMIT 5"
    assert g.apply_limit("select distinct a from t", 3, "tsql") == \
        "SELECT distinct TOP 3 a from t"
    assert g.apply_limit("SELECT a FROM t", 3, "tsql") == "SELECT TOP 3 a FROM t"
    assert g.apply_limit("SELECT TOP 5 a FROM t", 3, "tsql") == "SELECT TOP 3 a FROM t"  # clamped to cap
    assert g.apply_limit("SELECT a FROM t", 3, "db2") == \
        "SELECT a FROM t FETCH FIRST 3 ROWS ONLY"
    assert g.apply_limit("SELECT a FROM t FETCH FIRST 2 ROWS ONLY", 3, "db2") \
        .endswith("FETCH FIRST 2 ROWS ONLY")
    assert g.apply_limit("SELECT a FROM t", 3, "mongodb") == "SELECT a FROM t"
    assert g.apply_limit("SELECT a FROM t", 3, "postgres").endswith("LIMIT 3")


def test_ocient_warnings_only_for_ocient_without_key_filter():
    cat = sample_catalog(adapter="ocient")
    cat.table("orders").time_key = "order_ts"
    cat.table("orders").clustering_key = ["customer_id"]
    warns = g.ocient_warnings("SELECT COUNT(*) FROM orders", cat)
    assert len(warns) == 1 and "order_ts" in warns[0]
    assert g.ocient_warnings(
        "SELECT COUNT(*) FROM orders WHERE order_ts > '2026-01-01'", cat) == []
    assert g.ocient_warnings("SELECT COUNT(*) FROM customers", cat) == []
    assert g.ocient_warnings("SELECT COUNT(*) FROM orders",
                             sample_catalog(adapter="sqlite")) == []
    assert g.ocient_warnings("SELECT 1", None) == []


def _huge_catalog(rows=20_000_000):
    cat = sample_catalog()
    orders = cat.table("orders")
    orders.row_count = rows
    orders.time_key = "order_ts"
    orders.indexes = [{"name": "idx_cust", "columns": ["customer_id"]}]
    return cat


def test_huge_table_guard_blocks_star_and_unfiltered():
    cfg = make_config()
    cat = _huge_catalog()
    r = g.huge_table_guard("SELECT * FROM orders WHERE order_ts > '2026-01-01'", cat, cfg)
    assert not r["ok"] and any("SELECT *" in i for i in r["issues"])
    r = g.huge_table_guard("SELECT status, COUNT(*) FROM orders GROUP BY status", cat, cfg)
    assert not r["ok"] and any("no filter" in i for i in r["issues"])
    r = g.huge_table_guard(
        "SELECT status FROM orders WHERE customer_id = 7", cat, cfg)
    assert r["ok"] and not r["issues"]  # indexed-column filter passes
    # small table: no guard
    assert g.huge_table_guard("SELECT * FROM orders", sample_catalog(), cfg)["ok"]
    assert g.huge_table_guard("SELECT * FROM orders", None, cfg)["ok"]


def test_huge_table_guard_config_can_downgrade_to_warning():
    cfg = make_config()
    object.__setattr__(cfg, "guards", {**(cfg.guards or {}),
                                       "require_key_filter": False,
                                       "block_select_star": False})
    r = g.huge_table_guard("SELECT * FROM orders", _huge_catalog(), cfg)
    assert r["ok"] and r["warnings"] and not r["issues"]


class _FakeAdapter:
    def __init__(self, plan=None, boom=False):
        self.plan, self.boom = plan, boom
    def explain(self, sql):
        if self.boom:
            raise RuntimeError("no explain here")
        return self.plan


def test_explain_gate():
    cfg = make_config()
    assert g.explain_gate(object(), "SELECT 1", cfg)["ok"]  # no explain method
    assert g.explain_gate(_FakeAdapter(boom=True), "SELECT 1", cfg)["ok"]
    r = g.explain_gate(_FakeAdapter("Seq Scan rows=999999999"), "SELECT 1", cfg)
    assert not r["ok"] and r["estimated_rows"] == 999999999
    r = g.explain_gate(_FakeAdapter("Index Scan rows=42"), "SELECT 1", cfg)
    assert r["ok"] and r["estimated_rows"] == 42
    r = g.explain_gate(_FakeAdapter("no numbers here"), "SELECT 1", cfg)
    assert r["ok"] and r["estimated_rows"] is None
    # disabled / zero cap passes through without calling explain
    object.__setattr__(cfg, "guards", {**(cfg.guards or {}),
                                       "explain_cost_gate": False})
    assert g.explain_gate(_FakeAdapter("rows=999999999"), "SELECT 1", cfg)["ok"]


if __name__ == "__main__":
    run_tests(globals())
