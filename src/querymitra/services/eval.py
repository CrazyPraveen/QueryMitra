"""Eval harness: golden questions scored by execution accuracy + latency."""
import json
import time
from pathlib import Path

GOLDEN = [
    {"question": "how many customers are there?",
     "gold_sql": "SELECT COUNT(*) FROM customers"},
    {"question": "how many orders are there?",
     "gold_sql": "SELECT COUNT(*) FROM orders"},
    {"question": "orders by status",
     "gold_sql": "SELECT status, COUNT(*) FROM orders GROUP BY status"},
]


def run_eval(app, golden: list[dict] | None = None) -> dict:
    golden = golden or GOLDEN
    results = []
    for case in golden:
        started = time.time()
        try:
            answer = app.engine.ask(case["question"])
            _cols, gold_rows = app.adapter.execute_readonly(case["gold_sql"], 1000, 30)
            got = sorted(tuple(map(str, r)) for r in answer["rows"])
            want = sorted(tuple(map(str, r)) for r in gold_rows)
            # compare on the value columns the gold query defines
            correct = got == want or (len(got) == len(want) and
                                      all(g[-len(w):] == w for g, w in zip(got, want)))
            results.append({"question": case["question"], "correct": bool(correct),
                            "sql": answer["sql"],
                            "latency_ms": round((time.time() - started) * 1000)})
        except Exception as exc:
            results.append({"question": case["question"], "correct": False, "error": str(exc)})
    passed = sum(r["correct"] for r in results)
    return {"execution_accuracy": round(passed / max(len(results), 1), 3),
            "passed": passed, "total": len(results), "results": results}
