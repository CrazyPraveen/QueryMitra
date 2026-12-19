"""Regression: eval/questions_joins_big.jsonl (26 hard joins, 26 big
questions) must stay at 52/52 in mock mode with clean warnings."""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from run_questions_100 import score  # noqa: E402


def test_questions_joins_big_all_pass():
    cases = [json.loads(line) for line in
             (ROOT / "eval" / "questions_joins_big.jsonl")
             .read_text().splitlines() if line]
    assert len(cases) == 52
    counts = {c: sum(1 for x in cases if x["category"] == c)
              for c in ("join", "big")}
    assert counts == {"join": 26, "big": 26}, counts
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]
        results = score(cases, app.engine.ask, gold)
    failures = [(r["category"], r["question"], r["reason"]) for r in results
                if not r["ok"]]
    assert not failures, failures


if __name__ == "__main__":
    run_tests(globals())
