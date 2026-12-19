"""Regression: histogram/distribution/spread questions must return
bucketed data (not clarify) — eval/questions_histogram.jsonl 12/12,
bar chart with count as y, chosen column stated for table-only asks."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402


def test_histogram_eval_all_pass():
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_histogram.jsonl")
             .read_text().splitlines() if line]
    assert len(cases) == 12
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
    failures = [(r["question"], r["reason"]) for r in results if not r["ok"]]
    assert not failures, failures


def test_histogram_for_customers_chart_and_choice():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("Histogram for customers")
        assert out["intent"] == "chart", out
        assert out["rows"], out
        assert sum(r[-1] for r in out["rows"]) == 200, out["rows"]
        assert out["chart"]["chart_type"] == "bar", out["chart"]
        assert out["chart"]["y"] == "count", out["chart"]
        # table-only ask states which column was chosen + an alternative
        assert "signup_date" in out["explanation"], out["explanation"]
        assert "histogram of customer" in out["explanation"], out["explanation"]

        out = app.engine.ask("histogram of order amount")
        assert out["chart"] == {"chart_type": "bar", "x": "bucket_start",
                                "y": "count",
                                "title": "count by bucket_start"}, out["chart"]
        assert sum(r[-1] for r in out["rows"]) == 2000, out["rows"]


if __name__ == "__main__":
    run_tests(globals())
