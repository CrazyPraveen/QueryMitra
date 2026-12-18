import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests, sample_catalog
from ocientai.services import critic

CAT = sample_catalog()


def test_verify_sql_ok_and_unknown_table():
    ok = critic.verify_sql("SELECT status, COUNT(*) FROM orders GROUP BY status",
                           "orders by status", CAT)
    assert ok["ok"] and not ok["issues"]
    bad = critic.verify_sql("SELECT * FROM frobnicate", "show frobnicate", CAT)
    assert not bad["ok"] and "unknown table" in bad["issues"][0]
    assert critic.verify_sql("", "q", CAT)["ok"] is False
    assert critic.verify_sql(None, "q", CAT)["issues"] == ["no SQL generated"]
    # CTE names are not unknown tables
    cte = critic.verify_sql(
        "WITH x AS (SELECT status FROM orders) SELECT * FROM x", "q", CAT)
    assert cte["ok"], cte


def test_verify_sql_warnings_star_fanout_multijoin():
    r = critic.verify_sql("SELECT * FROM orders", "list orders", CAT)
    assert any("SELECT *" in w for w in r["warnings"])
    r = critic.verify_sql(
        "SELECT SUM(o.total_amount) FROM orders o "
        "JOIN customers c ON o.customer_id = c.customer_id",
        "total amount", CAT)
    assert any("fan-out" in w for w in r["warnings"])
    r = critic.verify_sql(
        "SELECT c.city, SUM(o.total_amount) FROM orders o "
        "JOIN customers c ON o.customer_id = c.customer_id "
        "JOIN products p ON p.product_id = o.order_id GROUP BY c.city",
        "revenue by city", CAT)
    assert any("multi-join" in w or "CTE" in w for w in r["warnings"])


def test_verify_sql_group_by_and_metric_reuse():
    r = critic.verify_sql("SELECT SUM(total_amount) FROM orders",
                          "revenue by status", CAT)
    assert not r["ok"] and any("GROUP BY" in i for i in r["issues"])
    metrics = [{"name": "revenue", "expression": "SUM(orders.total_amount)"}]
    r = critic.verify_sql("SELECT AVG(total_amount) FROM orders", "revenue",
                          CAT, metrics)
    assert any("metric 'revenue'" in w for w in r["warnings"])
    r = critic.verify_sql("SELECT SUM(total_amount) FROM orders", "revenue",
                          CAT, metrics)
    assert not any("metric" in w for w in r["warnings"])


def test_verify_sql_ocient_cost_warning():
    cat = sample_catalog(adapter="ocient")
    cat.table("orders").time_key = "order_ts"
    r = critic.verify_sql("SELECT COUNT(*) FROM orders", "count orders", cat)
    assert any("TimeKey" in w for w in r["warnings"])
    r = critic.verify_sql(
        "SELECT COUNT(*) FROM orders WHERE order_ts > '2026-01-01'",
        "count orders", cat)
    assert not any("TimeKey" in w for w in r["warnings"])


def test_mask_rows_analyst_vs_admin():
    cols = ["customer_name", "email", "city"]
    rows = [["Asha", "asha@example.com", "Chennai"],
            ["Bala", "bala@example.com", "Mumbai"]]
    masked, which = critic.mask_rows(cols, rows, "analyst", CAT)
    assert set(which) == {"customer_name", "email"}
    assert masked[0][2] == "Chennai"  # non-PII untouched
    assert "asha@example.com" not in str(masked)
    assert masked[0][1].startswith("a***") and masked[0][1].endswith(".com")
    assert masked[0][0] == "***"
    same, which = critic.mask_rows(cols, rows, "admin", CAT)
    assert same == rows and which == []
    assert critic.mask_rows(cols, [], "analyst", CAT) == ([], [])


def test_mask_rows_by_column_name_without_catalog():
    masked, which = critic.mask_rows(["phone", "amount"], [["9876543210", 5]],
                                     "analyst", None)
    assert which == ["phone"] and masked == [["***", 5]]
    masked, which = critic.mask_rows(["status"], [["completed"]], "analyst", None)
    assert which == [] and masked == [["completed"]]
    # None values mask safely
    masked, _ = critic.mask_rows(["email"], [[None]], "analyst", None)
    assert masked == [["***"]]


def test_explain_block_is_helpful():
    text = critic.explain_block("DELETE not allowed")
    assert "DELETE not allowed" in text and "read-only" in text


if __name__ == "__main__":
    run_tests(globals())
