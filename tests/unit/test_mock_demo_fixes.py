import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests
from ocientai.services import audit, critic


def test_default_role_owner_sees_pii_unmasked():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("list customers")
        assert out["masked_columns"] == []
        assert not any("masked" in w or "hidden" in w for w in out["warnings"])
        assert "@example.com" in str(out["rows"][0])
        # restricted role still masked, with a friendly privacy note
        out2 = app.engine.ask("list customers", role="analyst")
        assert "email" in out2["masked_columns"]
        assert any(w.startswith("Privacy:") for w in out2["warnings"])
    rows, masked = critic.mask_rows(["email"], [["a@b.com"]], "owner", None)
    assert rows == [["a@b.com"]] and masked == []


def test_output_guardrail_dates_years_small_and_derived_numbers():
    rows = [["Customer 1", "2025-01-24", 100.0], ["Customer 2", "2025-04-05", 300.0]]
    # the exact reported false positives: 2025 / -1 / -24 from a date
    assert audit.verify_narration_numbers(
        ["Top result signed up 2025-01-24, 2 rows, top 3 shown"], rows)["ok"]
    assert audit.verify_narration_numbers(
        ["Total 400, average 200, top share 75.0%, up 200 vs earlier, "
         "roughly 0.4 thousand"], rows)["ok"]
    bad = audit.verify_narration_numbers(["revenue was 999999 last week"], rows)
    assert not bad["ok"] and bad["invented_numbers"]


def test_mock_questions_make_sense_and_labelled():
    cases = {
        "How many customers?": "COUNT(*) AS total FROM customers",
        "Revenue by city": "JOIN customers d",
        "Top 5 customers": "ORDER BY total DESC LIMIT 5",
        "show top 5 customers by revenue": "SUM(m.total_amount)",
        "Top 5 products by revenue": "SUM(m.line_amount)",
        "total revenue by category": "JOIN products d",
        "compare app vs web orders": "channel IN",
        "orders by month": "substr(CAST(order_ts",
        "how many customers in Chennai": "city = 'Chennai'",
        "customers who signed up in 2025": "signup_date",
        "Average order value": "AVG(total_amount)",
    }
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        for question, fragment in cases.items():
            out = app.engine.ask(question)
            assert out["sql"] and fragment in out["sql"], (question, out["sql"])
            assert out["rows"], question
            assert out["mock_mode"] is True and out["provider"] == "mock"
            assert out["calibrated_confidence"]["score"] >= 0.8, \
                (question, out["calibrated_confidence"])
            assert not any("output guardrail" in w or "PII masked" in w
                           for w in out["warnings"]), (question, out["warnings"])


def test_mock_nonsense_clarifies_instead_of_guessing():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("orders banana spaceship")
        assert out["intent"] == "clarify" and out["sql"] is None
        assert "Demo mode (mock" in out["answer"]


if __name__ == "__main__":
    run_tests(globals())
