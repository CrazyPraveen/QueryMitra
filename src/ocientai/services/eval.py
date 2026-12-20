"""Eval harness: golden questions scored by execution accuracy + latency."""
import json
import time
from pathlib import Path

def catalog_golden(catalog) -> list[dict]:
    """Golden questions generated from the connected catalog alone."""
    out = []
    for table in catalog.tables:
        out.append({"question": f"how many {table.name} are there?",
                    "gold_sql": f"SELECT COUNT(*) FROM {table.name}"})
        dim = next((c for c in table.columns
                    if c.distinct_values and not c.name.endswith("_id")
                    and "name" not in c.name), None)
        if dim:
            out.append({"question": f"{table.name} by {dim.name}",
                        "gold_sql": f"SELECT {dim.name}, COUNT(*) FROM "
                                    f"{table.name} GROUP BY {dim.name}"})
            out.append({"question": f"top 5 {dim.name} values in "
                                    f"{table.name} by count",
                        "gold_sql": f"SELECT {dim.name}, COUNT(*) FROM "
                                    f"{table.name} GROUP BY {dim.name} "
                                    f"ORDER BY COUNT(*) DESC LIMIT 5"})
        measure = next((c for c in table.columns
                        if not c.name.endswith("_id") and any(
                            x in (c.data_type or "").lower() for x in
                            ("int", "real", "float", "double", "decimal",
                             "numeric"))), None)
        if measure:
            out.append({"question": f"total {measure.name.replace('_', ' ')} "
                                    f"in {table.name}",
                        "gold_sql": f"SELECT SUM({measure.name}) FROM "
                                    f"{table.name}"})
    return out


# Template fallback only; run_eval prefers catalog-generated golden.
GOLDEN = [{"question": "how many {table} are there?",
           "gold_sql": "SELECT COUNT(*) FROM {table}"}]


def run_eval(app, golden: list[dict] | None = None) -> dict:
    if not golden:
        try:
            golden = catalog_golden(app.store.load_catalog())
        except Exception:
            golden = GOLDEN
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
    if base is None:
        try:
            base = catalog_golden(store.load_catalog())
        except Exception:
            base = GOLDEN
    golden = list(base)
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
