"""Regression: live-browser bugs (space stripping, NBSP, exact phrasings)."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, make_app, run_tests

from ocientai.services import entity_link, scope as scope_svc


def test_normalise_whitespace_nbsp_tabs_multi():
    assert entity_link.normalise_whitespace(
        "Month\u00a0over\tmonth  revenue\n growth ") == \
        "Month over month revenue growth"
    out, _ = entity_link.normalise_question(
        "Which\u00a0customers\tnever  placed a completed order?")
    assert out == "Which customers never placed a completed order?"


def test_scope_classify_nbsp_question_in_scope():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        catalog = app.store.load_catalog()
        for q in ("Month\u00a0over\tmonth  revenue growth",
                  "Which\u00a0customers never placed a completed order?"):
            verdict = scope_svc.classify(q, catalog)
            assert verdict["scope"] == "in_scope", (q, verdict)


def test_exact_phrasings_and_whitespace_variants():
    variants = [
        "Which customers never placed a completed order?",
        "Which\u00a0customers\tnever  placed a completed order?",
        "Month over month revenue growth",
        "Month\u00a0over\tmonth  revenue growth",
        "Month-over-month revenue growth",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold_anti = app.adapter.execute_readonly(
            "SELECT c.customer_name FROM customers c WHERE NOT EXISTS "
            "(SELECT 1 FROM orders o WHERE o.customer_id=c.customer_id "
            "AND o.status='completed')", 1000, 30)[1]
        gold_mom = app.adapter.execute_readonly(
            "WITH m AS (SELECT substr(order_ts,1,7) AS period, "
            "SUM(total_amount) AS total FROM orders GROUP BY period) "
            "SELECT period, total, ROUND(100.0*(total-LAG(total) OVER "
            "(ORDER BY period))/LAG(total) OVER (ORDER BY period),2) "
            "AS growth_pct FROM m", 1000, 30)[1]
        for q in variants:
            out = app.engine.ask(q)
            sql = (out.get("sql") or "").upper()
            if "customers" in q.lower() or "customers" in q:
                assert "NOT EXISTS" in sql, (q, out)
                assert [list(r) for r in out.get("rows")] == [list(r) for r in gold_anti], (q, out.get("rows"))
            else:
                assert "LAG(" in sql and "GROWTH_PCT" in sql, (q, out)
                assert [list(r) for r in out.get("rows")] == [list(r) for r in gold_mom], (q, out.get("rows")[:2])


def test_question_box_space_key_inserts_space():
    for rel in ("src/ocientai/static/index.html", "index.html",
                "docs/index.html"):
        html = (ROOT / rel).read_text()
        assert "qEl.setRangeText(' ',s,en,'end')" in html, rel
        assert "e.code==='Space'" in html, rel
        # NBSP from paste/IME normalised to ordinary spaces on input
        assert "replace(/\\u00a0/g,' ')" in html, rel


if __name__ == "__main__":
    run_tests(globals())
