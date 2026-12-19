"""v1.4 improvements: pool, parallel/incremental profiling, caches, SSE,
export/pagination, scheduler/webhooks, metrics, backup, bench."""
import json
import os
import sys
import tempfile
import threading
import urllib.request
from dataclasses import replace
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["OA_LLM_PROVIDER"] = "mock"

from ocientai.adapters.embeddings import embed_batched
from ocientai.adapters.pool import ConnectionPool, pooled_adapter
from ocientai.adapters.sqlite_db import SqliteAdapter
from ocientai.api.server import App, make_handler
from ocientai.config import load_config
from ocientai.services import automation, pipeline
from ocientai.services.bench import run_bench
from ocientai.services.export import iter_csv, iter_json_lines, paginate
from ocientai.services.history_mining import mine_history
from ocientai.services.retrieval import BM25, cached_bm25
from ocientai.services.sample import create_sample_db
from ocientai.services.store import Store

ROOT = Path(__file__).parents[1]


def make_app(tmp, **perf):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    config = replace(load_config(ROOT / "config" / "app.toml"),
                     store_path=str(Path(tmp) / "store.db"))
    if perf:
        config = replace(config, performance={**config.performance, **perf})
    app = App(config, db)
    app.run("all")
    return app


def test_pool_reuses_and_bounds():
    made = []

    class Conn:
        def rollback(self): pass
        def close(self): pass
    pool = ConnectionPool(lambda: made.append(Conn()) or made[-1], size=2,
                          timeout=0.2)
    a, b = pool.acquire(), pool.acquire()
    a.close()
    c = pool.acquire()  # reuses a's connection
    assert pool.stats["created"] == 2 and pool.stats["reused"] == 1
    try:
        pool.acquire()
        raise AssertionError("pool should time out when exhausted")
    except TimeoutError:
        pass
    b.close(); c.close(); pool.close_all()


def test_pooled_sqlite_adapter():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "s.db"))
        adapter = pooled_adapter(SqliteAdapter(db), size=3)
        for _ in range(5):
            cols, rows = adapter.execute_readonly(
                "SELECT COUNT(*) FROM customers", 1, 5)
            assert rows[0][0] > 0
        assert adapter.pool.stats["created"] <= 3
        assert adapter.pool.stats["reused"] >= 2


def test_pooled_generic_adapter_no_recursion():
    """Regression: pooled generic (MySQL/TiDB) adapter must not recurse.

    Bug: factory was adapter._connect while _connect_override was set to
    pool.acquire, and _connect() delegates to the override, so acquire
    recursed until the pool was exhausted and timed out.
    """
    from ocientai.adapters.generic_dbapi import GenericDbApiAdapter
    from ocientai.adapters.mongo_db import MongoAdapter

    class Conn:
        def rollback(self): pass
        def close(self): pass

    # live path: no override, _connect() builds the driver connection
    class FakeGeneric:
        name = "mysql"
        def __init__(self):
            self._connect_override = None
            self.made = 0
        def _connect(self):
            if self._connect_override is not None:
                return self._connect_override()
            self.made += 1
            return Conn()

    fake = pooled_adapter(FakeGeneric(), size=2, timeout=0.5)
    for _ in range(5):
        conn = fake._connect()
        conn.close()
    assert fake.made == 1  # one raw connection, reused via pool
    assert fake.pool.stats["created"] == 1
    assert fake.pool.stats["reused"] == 4
    assert fake.pool.stats["timeouts"] == 0
    # bounded: holding both slots makes the next acquire time out
    held = [fake._connect(), fake._connect()]
    try:
        fake._connect()
        raise AssertionError("pool should time out when exhausted")
    except TimeoutError:
        pass
    for conn in held:
        conn.close()
    fake.pool.close_all()

    # test-fake path: real adapter with injected connect override
    made = []
    adapter = pooled_adapter(
        GenericDbApiAdapter(
            "mysql", connect=lambda: made.append(Conn()) or made[-1]),
        size=2, timeout=0.5)
    for _ in range(5):
        conn = adapter._connect()
        conn.close()
    assert len(made) == 1
    assert adapter.pool.stats["timeouts"] == 0
    adapter.pool.close_all()

    # Mongo has _connect_override but no _connect: returned unchanged
    mongo = MongoAdapter(connect=lambda: object())
    assert pooled_adapter(mongo, size=4) is mongo
    assert getattr(mongo, "pool", None) is None


def test_incremental_and_parallel_profiling():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        again = pipeline.run_profiling(app.adapter, app.store, app.config)
        assert again.profile_stats["profiled"] == []  # unchanged: all skipped
        assert len(again.profile_stats["skipped"]) == len(again.tables)
        # change data -> fingerprint changes -> re-profiled
        import sqlite3
        raw = sqlite3.connect(str(Path(tmp) / "sample.db"))
        raw.execute("INSERT INTO customers (customer_id, customer_name, city, segment,"
                    " signup_date) VALUES (99999, 'X', 'Chennai', 'retail',"
                    " '2026-01-01')")
        raw.commit(); raw.close()
        changed = pipeline.run_profiling(app.adapter, app.store, app.config)
        assert "customers" in changed.profile_stats["profiled"]


def test_sampling_strategy_and_fingerprint():
    assert pipeline.sampling_strategy(100, 1000)["mode"] == "exact"
    assert pipeline.sampling_strategy(50000, 1000)["mode"] == "sample"
    huge = pipeline.sampling_strategy(100_000_000, 100000)
    assert huge["mode"] == "huge_sample" and huge["sample_size"] <= 100000
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "s.db"))
        adapter = SqliteAdapter(db)
        fp = adapter.table_fingerprint("orders", "order_ts")
        assert fp["row_count"] > 0 and fp["max_key"]


def test_store_cache_wal_backup_restore():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        mode = app.store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal"
        catalog = app.store.load_catalog()
        catalog.tables.clear()  # mutating the copy must not poison cache
        assert app.store.load_catalog().tables
        backup = str(Path(tmp) / "backup.db")
        assert app.store.backup(backup)["bytes"] > 0
        app.store.save_question("q", "how many customers?")
        app.store.restore(backup)
        assert app.store.load_catalog().tables
        assert app.store.prewarm()["tables"] > 0


def test_bm25_index_cache_and_batch_embeddings():
    docs = ["orders amount channel", "customers city segment"]
    assert cached_bm25(docs) is cached_bm25(list(docs))
    assert BM25(docs).scores("orders")[0] > 0

    class FakeEmbedder:
        def __init__(self): self.calls = []
        def embed(self, texts):
            self.calls.append(len(texts))
            return [[1.0, 0.0]] * len(texts)
    fake = FakeEmbedder()
    vectors = embed_batched(fake, ["a"] * 130, batch_size=64)
    assert len(vectors) == 130 and fake.calls == [64, 64, 2]


def test_export_and_pagination():
    rows = [[i, f"n{i}"] for i in range(25)]
    page = paginate(rows, page=2, page_size=10)
    assert page["total_pages"] == 3 and page["rows"][0] == [10, "n10"]
    csv_text = "".join(iter_csv(["id", "name"], rows, chunk_rows=10))
    assert csv_text.startswith("id,name") and "24,n24" in csv_text
    lines = list(iter_json_lines(["id"], [[1], [2]]))
    assert json.loads(lines[1]) == {"id": 2}


def test_cron_scheduler_and_webhook():
    assert automation.cron_matches("0 2 * * *", datetime(2026, 12, 19, 2, 0))
    assert not automation.cron_matches("0 2 * * *", datetime(2026, 12, 19, 3, 0))
    assert automation.cron_matches("*/15 * * * *", datetime(2026, 12, 19, 2, 30))
    assert automation.cron_matches("0 7 * * 1-5", datetime(2026, 12, 21, 7, 0))  # Mon
    ran = []
    scheduler = automation.Scheduler()
    scheduler.add("job", "* * * * *", lambda: ran.append(1) or {"ok": 1})
    assert scheduler.run_due(datetime(2026, 12, 19, 2, 0))[0]["ok"]
    assert scheduler.run_due(datetime(2026, 12, 19, 2, 0)) == []  # once/minute
    sent = {}

    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass
    assert automation.send_webhook(
        "https://example.invalid/hook", {"event": "x"},
        opener=lambda req, timeout: sent.update(
            body=json.loads(req.data)) or Resp())
    assert sent["body"]["event"] == "x"
    assert not automation.send_webhook("", {})


def test_history_auto_approve_threshold():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        config = replace(app.config, history_mining={
            **app.config.history_mining, "auto_approve_threshold": 1.5})
        rows = [{"sql": "SELECT status, COUNT(*) FROM orders GROUP BY status"}] * 3
        result = mine_history(app.adapter, app.store, config, rows=rows)
        assert result["auto_approved"] == 1
        assert any(e["source"] == "history" for e in app.store.examples())


def test_api_stream_export_ready_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            def post(path, payload):
                req = urllib.request.Request(
                    base + path, data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, resp.read().decode()
            status, body = post("/api/chat/stream",
                                {"question": "how many customers are there?"})
            assert status == 200 and "event: result" in body and "event: done" in body
            status, body = post("/api/export", {
                "sql": "SELECT city, COUNT(*) AS n FROM customers GROUP BY city",
                "format": "csv"})
            assert status == 200 and body.startswith("city,n")
            status, body = post("/api/chat", {
                "question": "list customers by city", "page": 1, "page_size": 2})
            assert json.loads(body)["pagination"]["page_size"] == 2
            with urllib.request.urlopen(base + "/api/ready", timeout=5) as resp:
                assert json.loads(resp.read())["ready"] is True
            with urllib.request.urlopen(base + "/metrics", timeout=5) as resp:
                text = resp.read().decode()
            assert "ocientai_up" in text and "ocientai_questions_total" in text
        finally:
            server.shutdown()


def test_bench_and_scheduler_wiring():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        report = run_bench(app, repeats=1)
        assert report["ask_latency_ms"]["p50"] >= 0
        assert report["profiling"]["tables"] > 0
        scheduler = automation.build_scheduler(app)
        assert {"run_all", "drift", "anomaly", "digest",
                "retrain_check"} <= set(scheduler.jobs)
        check = automation.retrain_check(app)
        assert "retrain_recommended" in check


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
    print("ok")
