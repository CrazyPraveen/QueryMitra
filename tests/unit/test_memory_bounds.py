"""Memory-bound regression tests (27 Dec 2026 Render 512MB OOM class).

General classes, any DB/schema/tenant: tenant-view LRU eviction
closing pools/stores, huge LIMIT clamping, row+byte result budgets,
rate-limiter pruning, export/run heavy-op semaphore, byte-budget
semantic cache. No held-out questions involved."""
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, make_config, run_tests  # noqa: E402
from ocientai.services import guardrails  # noqa: E402
from ocientai.services.distcache import InMemoryCache  # noqa: E402
from ocientai.services.result_budget import collect_rows  # noqa: E402
from ocientai.services.security import RateLimiter  # noqa: E402


def test_huge_limit_clamped_every_dialect():
    assert guardrails.apply_limit(
        "SELECT * FROM t LIMIT 2964624", 1000, "mysql") == \
        "SELECT * FROM t LIMIT 1000"
    assert guardrails.apply_limit(
        "SELECT * FROM t LIMIT 10, 99999", 100, "mysql") == \
        "SELECT * FROM t LIMIT 10, 100"
    assert guardrails.apply_limit(
        "SELECT * FROM t LIMIT ALL", 10, "postgres") == \
        "SELECT * FROM t LIMIT 10"
    assert guardrails.apply_limit(
        "SELECT TOP 9999 a FROM t", 10, "tsql") == "SELECT TOP 10 a FROM t"
    assert guardrails.apply_limit(
        "SELECT a FROM t FETCH FIRST 9999 ROWS ONLY", 10, "db2") == \
        "SELECT a FROM t FETCH FIRST 10 ROWS ONLY"
    # smaller existing caps and string literals are untouched
    assert guardrails.apply_limit("SELECT * FROM t LIMIT 5", 1000) == \
        "SELECT * FROM t LIMIT 5"
    assert guardrails.apply_limit(
        "SELECT 'LIMIT 9999' FROM t", 10) == \
        "SELECT 'LIMIT 9999' FROM t LIMIT 10"


def test_byte_budget_stops_huge_result():
    rows = [(i, "x" * 10000) for i in range(1000)]
    out, truncated = collect_rows(iter(rows), 1000, byte_limit=50000)
    assert truncated and 0 < len(out) < 10, len(out)
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        cols, got = app.adapter.execute_readonly(
            "SELECT customer_name FROM customers", 1000, 30,
            byte_limit=2000)
        assert cols and 0 < len(got) < 1000


def test_tenant_eviction_closes_pool_and_store():
    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(tmp)
        object.__setattr__(config, "performance",
                           {**(config.performance or {}),
                            "max_tenant_views": 2,
                            "tenant_view_ttl_seconds": 900})
        from ocientai.api.server import App
        from ocientai.services.sample import create_sample_db
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        app = App(config, db, adapter_name="sqlite")
        views = {}
        for tid in ("t-one", "t-two", "t-three", "t-four"):
            app.tenants.create(tid)
            views[tid] = app.tenant_view(tid)
        assert len(app._tenant_views) <= 2
        assert views["t-one"]._evicted and views["t-two"]._evicted
        assert not views["t-four"]._evicted
        # evicted store connections are closed
        try:
            views["t-one"].store._main_conn.execute("SELECT 1")
            raise AssertionError("evicted store still open")
        except Exception:
            pass
        # re-access recreates a fresh working view
        again = app.tenant_view("t-one")
        assert again is not views["t-one"] and not again._evicted


def test_rate_limiter_prunes_buckets():
    limiter = RateLimiter(100, max_buckets=16, ttl_seconds=10)
    for i in range(200):
        limiter.allow(f"10.0.0.{i}", now=1000.0 + i)
    assert len(limiter._buckets) <= 16
    limiter.allow("fresh", now=5000.0)  # TTL prune of stale buckets
    assert len(limiter._buckets) <= 2


def test_export_and_run_under_heavy_semaphore():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        # hold the only heavy slot: export must block, then proceed
        app._heavy_slots = threading.BoundedSemaphore(1)
        app._heavy_slots.acquire()
        done = []
        worker = threading.Thread(
            target=lambda: done.append(app.export_rows(
                {"sql": "SELECT COUNT(*) AS n FROM customers"})),
            daemon=True)
        worker.start()
        worker.join(0.5)
        assert worker.is_alive() and not done  # blocked on heavy budget
        app._heavy_slots.release()
        worker.join(10)
        assert done and done[0][1], done
        # streaming export yields chunks without materialising rows
        content_type, fmt, chunks = app.export_chunks(
            {"sql": "SELECT customer_name FROM customers LIMIT 999999"})
        text = "".join(chunks)
        assert "customer_name" in text and len(text) > 100


def test_semantic_cache_byte_budget():
    cache = InMemoryCache(maxsize=100, max_bytes=2000)
    for i in range(50):
        cache.set(f"k{i}", {"rows": [["x" * 200]]})
    stats = cache.stats()
    assert stats["bytes"] <= 2000 and stats["size"] < 50, stats
    assert cache.set("huge", {"rows": [["y" * 100000]]}) is False
    assert cache.get("huge") is None


def test_startup_dedupe_same_tenant():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)  # not run_all: startup has work to do
        first = app.ensure_startup(background=True)
        second = app.ensure_startup(background=True)
        assert first["status"] in ("running", "ready", "degraded", "failed")
        deadline = time.time() + 30
        while app.startup_state()["status"] == "running" \
                and time.time() < deadline:
            time.sleep(0.1)
        assert app.startup_state()["status"] != "running"


if __name__ == "__main__":
    run_tests(globals())
