"""Concurrent-user load harness (simulated users, honest limits).

Simulates N concurrent users asking a mix of repeated (cacheable) and
varied questions through the real chat path, reporting throughput,
p50/p95 latency, error rate and semantic-cache hit rate. This proves
the code path under concurrency on THIS machine; it is not a
substitute for load-testing the deployed topology (replicas, Redis,
real LLM, real DB) at 1-crore-user scale.
"""
from __future__ import annotations

import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from ocientai.services.bench import QUESTIONS, _percentile


def run_loadtest(app, users: int = 50, questions_per_user: int = 4,
                 questions: list[str] | None = None,
                 tenant_id: str = "default") -> dict:
    pool_q = questions
    if not pool_q:
        try:
            catalog = app.store.load_catalog()
            pool_q = [f"how many {table.name} are there?"
                      for table in catalog.tables[:4]] or QUESTIONS
        except Exception:
            pool_q = QUESTIONS
    latencies: list[float] = []
    outcomes: dict[str, int] = {}
    cached = errors = 0
    lock = threading.Lock()

    def one_user(user_idx: int) -> None:
        nonlocal cached, errors
        for i in range(questions_per_user):
            # 3/4 repeated questions (cacheable), 1/4 varied by user
            q = pool_q[(user_idx + i) % len(pool_q)] if i % 4 else \
                pool_q[user_idx % len(pool_q)]
            started = time.perf_counter()
            try:
                result = app.chat(q, session_id=f"load-{user_idx}",
                                  tenant_id=tenant_id) \
                    if "tenant_id" in app.chat.__code__.co_varnames \
                    else app.chat(q, session_id=f"load-{user_idx}")
                outcome = result.get("outcome", "?")
                hit = bool(result.get("cached"))
            except Exception as exc:  # count, never crash the harness
                outcome, hit = f"error:{type(exc).__name__}", False
            elapsed = (time.perf_counter() - started) * 1000
            with lock:
                latencies.append(elapsed)
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
                cached += int(hit)
                errors += int(outcome.startswith("error"))

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, users)) as ex:
        list(ex.map(one_user, range(users)))
    wall = time.perf_counter() - started
    total = len(latencies)
    return {
        "users": users, "questions_per_user": questions_per_user,
        "total_questions": total, "tenant_id": tenant_id,
        "wall_seconds": round(wall, 3),
        "throughput_qps": round(total / wall, 2) if wall else None,
        "latency_ms": {"mean": round(statistics.mean(latencies), 1)
                       if latencies else 0,
                       "p50": _percentile(latencies, 50),
                       "p95": _percentile(latencies, 95),
                       "max": round(max(latencies), 1) if latencies else 0},
        "cache_hits": cached,
        "cache_hit_rate": round(cached / total, 4) if total else 0.0,
        "errors": errors, "error_rate": round(errors / total, 4) if total else 0.0,
        "outcomes": outcomes,
        "note": "simulated concurrency on this machine/mock; not a "
                "production topology load test",
    }
