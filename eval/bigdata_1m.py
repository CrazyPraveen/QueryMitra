"""1M-rows-per-table local test: generate, Run All, latency, guards.

Usage: python3 eval/bigdata_1m.py [--rows 1000000] [--keep]
DB is written under data/ (gitignored) and deleted unless --keep.
Honest scope: SQLite on this machine, mock LLM. Proves profiling
sampling/distinct caps/guards/latency code paths at 1M rows/table;
not Ocient, not production topology.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sqlite3
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["OA_LLM_PROVIDER"] = "mock"

CITIES = "CASE n%6 WHEN 0 THEN 'Chennai' WHEN 1 THEN 'Coimbatore' WHEN 2 THEN 'Bengaluru' WHEN 3 THEN 'Mumbai' WHEN 4 THEN 'Delhi' ELSE 'Hyderabad' END"
SEGMENTS = "CASE n%3 WHEN 0 THEN 'retail' WHEN 1 THEN 'wholesale' ELSE 'enterprise' END"
STATUSES = "CASE n%6 WHEN 0 THEN 'pending' WHEN 1 THEN 'cancelled' WHEN 2 THEN 'refunded' ELSE 'completed' END"
CATEGORIES = "CASE n%4 WHEN 0 THEN 'electronics' WHEN 1 THEN 'apparel' WHEN 2 THEN 'grocery' ELSE 'furniture' END"


def generate(path: Path, rows: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript("""
    PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
    CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, customer_name TEXT,
        email TEXT, city TEXT, segment TEXT, signup_date TEXT);
    CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_name TEXT,
        category TEXT, unit_price REAL);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY,
        customer_id INTEGER REFERENCES customers(customer_id), order_ts TEXT,
        status TEXT, total_amount REAL, channel TEXT);
    CREATE TABLE order_items (order_id INTEGER REFERENCES orders(order_id),
        product_id INTEGER REFERENCES products(product_id), quantity INTEGER,
        line_amount REAL);
    CREATE TABLE events (event_id INTEGER PRIMARY KEY, customer_id INTEGER,
        event_ts TEXT, event_type TEXT, device TEXT);
    """)
    seq = (f"WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq"
           f" WHERE n < {rows}) ")
    stmts = [
        f"""INSERT INTO customers {seq} SELECT n, 'Customer '||n,
            'customer'||n||'@example.com', {CITIES}, {SEGMENTS},
            printf('2025-%02d-%02d', n%12+1, n%28+1) FROM seq""",
        f"""INSERT INTO products {seq} SELECT n, 'Product '||n, {CATEGORIES},
            99 + (n*37 % 49900) FROM seq""",
        f"""INSERT INTO orders {seq} SELECT n, (n*7919 % {rows})+1,
            printf('2026-%02d-%02d %02d:00:00', n%12+1, n%28+1, n%24),
            {STATUSES}, 199 + (n*104729 % 99800),
            CASE n%3 WHEN 0 THEN 'app' WHEN 1 THEN 'web' ELSE 'store' END
            FROM seq""",
        f"""INSERT INTO order_items {seq} SELECT n, (n*31 % {rows})+1,
            n%5+1, 99 + (n*15485863 % 19900) FROM seq""",
        f"""INSERT INTO events {seq} SELECT n, (n*104729 % {rows})+1,
            printf('2026-%02d-%02d %02d:00:00', n%12+1, n%28+1, n%24),
            CASE n%5 WHEN 0 THEN 'login' WHEN 1 THEN 'view' WHEN 2 THEN 'click'
                 WHEN 3 THEN 'purchase' ELSE 'logout' END,
            CASE n%3 WHEN 0 THEN 'android' WHEN 1 THEN 'ios' ELSE 'web' END
            FROM seq""",
        "CREATE INDEX idx_orders_ts ON orders(order_ts)",
        "CREATE INDEX idx_orders_customer ON orders(customer_id)",
        "CREATE INDEX idx_items_order ON order_items(order_id)",
        "CREATE INDEX idx_events_customer ON events(customer_id)",
    ]
    timings = {}
    for stmt in stmts:
        started = time.perf_counter()
        conn.execute(stmt)
        conn.commit()
        timings[stmt.split()[2] if stmt.startswith("INSERT") else "indexes"] = \
            round(time.perf_counter() - started, 2)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("customers", "products", "orders", "order_items",
                        "events")}
    conn.close()
    return {"counts": counts, "insert_seconds": timings,
            "db_mb": round(path.stat().st_size / 1e6, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    db = ROOT / "data" / "big1m.db"
    store = ROOT / "data" / "big1m-store.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(store) + suffix).unlink(missing_ok=True)
    report = {"rows_per_table_target": args.rows}
    started = time.perf_counter()
    report["generate"] = generate(db, args.rows)
    report["generate_seconds"] = round(time.perf_counter() - started, 2)

    from ocientai.api.server import App
    from ocientai.config import load_config
    config = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(config, "store_path", str(store))
    app = App(config, str(db), adapter_name="sqlite")
    started = time.perf_counter()
    report["run_all"] = app.run("all")
    report["run_all_seconds"] = round(time.perf_counter() - started, 2)
    catalog = app.store.load_catalog()
    report["catalog"] = {
        t.name: {"row_count": t.row_count, "columns": len(t.columns),
                 "distinct_values_stored": {
                     c.name: len(c.distinct_values or [])
                     for c in t.columns if c.distinct_values}}
        for t in catalog.tables}
    questions = ["how many customers are there?", "revenue by city",
                 "orders by status", "top 5 products by revenue",
                 "how many orders in Chennai?",
                 "Show histogram for orders placed last 10 months in "
                 "interval of week bases",
                 "what is the weather today?"]
    latencies, answers = [], {}
    for q in questions:
        for _ in range(3):
            started = time.perf_counter()
            result = app.chat(q)
            latencies.append((time.perf_counter() - started) * 1000)
        answers[q] = {"outcome": result.get("outcome"),
                      "rows": len(result.get("rows") or []),
                      "cached": bool(result.get("cached"))}
    latencies.sort()
    report["questions"] = answers
    report["latency_ms"] = {
        "p50": round(statistics.median(latencies), 1),
        "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "max": round(max(latencies), 1), "samples": len(latencies)}
    # huge-table guards: SELECT * / unfiltered scan on 1M-row table.
    # (Guard threshold is 10M by default; temporarily lower to prove path.)
    from ocientai.services import guardrails
    guards = dict(getattr(config, "guards", {}) or {})
    guards["huge_table_rows"] = 1_000_000
    object.__setattr__(config, "guards", guards)
    star = guardrails.huge_table_guard("SELECT * FROM orders", catalog, config)
    report["guards"] = {
        "select_star_blocked_at_1m_threshold": not star["ok"],
        "guard_issues": star["issues"],
        "write_rejected": _write_rejected(),
    }
    report["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    print(json.dumps(report, indent=2, default=str))
    if not args.keep:
        db.unlink(missing_ok=True)
        for suffix in ("", "-wal", "-shm"):
            Path(str(store) + suffix).unlink(missing_ok=True)


def _write_rejected() -> bool:
    from ocientai.services import guardrails
    try:
        guardrails.validate_sql("DELETE FROM orders WHERE order_id=1")
        return False
    except Exception:
        return True


if __name__ == "__main__":
    main()
