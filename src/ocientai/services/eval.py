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
    {"question": "how many products are there?",
     "gold_sql": "SELECT COUNT(*) FROM products"},
    {"question": "how many events are there?",
     "gold_sql": "SELECT COUNT(*) FROM events"},
    {"question": "customers by city",
     "gold_sql": "SELECT city, COUNT(*) FROM customers GROUP BY city"},
    {"question": "customers by segment",
     "gold_sql": "SELECT segment, COUNT(*) FROM customers GROUP BY segment"},
    {"question": "orders by channel",
     "gold_sql": "SELECT channel, COUNT(*) FROM orders GROUP BY channel"},
    {"question": "products by category",
     "gold_sql": "SELECT category, COUNT(*) FROM products GROUP BY category"},
    {"question": "events by device",
     "gold_sql": "SELECT device, COUNT(*) FROM events GROUP BY device"},
    {"question": "total revenue by status",
     "gold_sql": "SELECT status, SUM(total_amount) FROM orders GROUP BY status"},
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
    report = {"execution_accuracy": round(passed / max(len(results), 1), 3),
            "passed": passed, "total": len(results), "results": results}
    store = getattr(app, "store", None)
    if store is not None:
        model = getattr(getattr(app, "config", None), "llm", None)
        store.record_eval(getattr(model, "model", "unknown"), report)
    return report


def grow_golden(store, base: list[dict] | None = None) -> list[dict]:
    """Layer 14: golden set auto-grown from approved/feedback/history
    queries only. Seed-table templates are excluded: they are generated
    patterns, not human-verified golden questions, and at 10/table they
    would swamp the eval denominator."""
    golden = list(base or GOLDEN)
    seen = {g["question"].lower() for g in golden}
    for example in store.examples():
        if example.get("source") == "seed_table":
            continue
        if example["question"].lower() not in seen and example["sql"]:
            golden.append({"question": example["question"],
                           "gold_sql": example["sql"]})
            seen.add(example["question"].lower())
    return golden


def regression_report(store) -> dict:
    """Per-model eval history + latest-vs-previous delta (regression gate)."""
    history = store.eval_history()
    by_model: dict[str, list] = {}
    for run in history:
        by_model.setdefault(run["model"], []).append(run)
    summary = {}
    for model, runs in by_model.items():
        latest = runs[0]
        previous = runs[1] if len(runs) > 1 else None
        summary[model] = {
            "runs": len(runs), "latest_accuracy": latest["accuracy"],
            "delta_vs_previous": (round(latest["accuracy"] - previous["accuracy"], 3)
                                  if previous else None),
            "regression": bool(previous and latest["accuracy"] < previous["accuracy"]),
        }
    return {"models": summary, "total_runs": len(history)}
