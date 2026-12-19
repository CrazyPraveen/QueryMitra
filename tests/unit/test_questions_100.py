"""Regression: eval/questions_100.jsonl (10 unwanted, 80 unseen data,
10 few-shot) must stay at 100/100 in mock mode with clean warnings."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402


def test_questions_100_all_pass():
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_100.jsonl").read_text().splitlines() if line]
    assert len(cases) == 100
    counts = {c: sum(1 for x in cases if x["category"] == c)
              for c in ("unwanted", "data", "fewshot")}
    assert counts == {"unwanted": 10, "data": 80, "fewshot": 10}, counts
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
    failures = [(r["category"], r["question"], r["reason"]) for r in results
                if not r["ok"]]
    assert not failures, failures


if __name__ == "__main__":
    run_tests(globals())
