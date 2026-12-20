"""Benchmark: ask latency percentiles + profiling throughput (`make bench`).

Uses the configured provider (mock in CI) so numbers compare code paths,
not model speed; run with a real model to measure end-to-end latency.
"""
import statistics
import time

from ocientai.services.tuning import tune_list

QUESTIONS = tune_list("bench", "questions",
    ["how many rows are in {table}?", "count by {dimension} in {table}",
     "top 5 {dimension} values in {table} by count"])


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[rank], 1)


def run_bench(app, questions: list[str] | None = None, repeats: int = 3,
              profile: bool = True) -> dict:
    if not questions:
        try:
            catalog = app.store.load_catalog()
            questions = []
            for table in catalog.tables[:4]:
                questions.append(f"how many {table.name} are there?")
        except Exception:
            questions = QUESTIONS
    latencies, outcomes = [], {}
    for _ in range(max(1, repeats)):
        for question in questions:
            started = time.perf_counter()
            result = app.engine.ask(question)
            latencies.append((time.perf_counter() - started) * 1000)
            outcomes[result.get("outcome", "?")] = \
                outcomes.get(result.get("outcome", "?"), 0) + 1
    report = {"questions": len(latencies), "outcomes": outcomes,
              "ask_latency_ms": {
                  "mean": round(statistics.mean(latencies), 1),
                  "p50": _percentile(latencies, 50),
                  "p95": _percentile(latencies, 95),
                  "max": round(max(latencies), 1)}}
    started = time.perf_counter()
    for _ in range(20):
        app.store.load_catalog()
        app.store.load_glossary()
        app.store.examples()
    report["store_load_ms_per_call"] = round(
        (time.perf_counter() - started) * 1000 / 20, 2)
    if profile:
        from ocientai.services import pipeline
        started = time.perf_counter()
        catalog = pipeline.run_profiling(app.adapter, app.store, app.config)
        elapsed = time.perf_counter() - started
        report["profiling"] = {
            "tables": len(catalog.tables), "seconds": round(elapsed, 3),
            "tables_per_second": round(len(catalog.tables) / elapsed, 1)
            if elapsed else None,
            "workers": int(app.config.perf_flag("profile_workers", 4))}
    return report
