import sqlite3, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, make_config, raises, run_tests
from ocientai.adapters.sqlite_db import SqliteAdapter
from ocientai.services import pipeline
from ocientai.services.sample import create_sample_db
from ocientai.services.store import Store


def test_run_metadata_profiling_glossary_all():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        assert app.run("metadata") == {"tables": 5}
        profiled = app.run("profiling")
        assert profiled["tables"] == 5 and profiled["joins"] >= 3
        cat = app.store.load_catalog()
        orders = cat.table("orders")
        assert orders.row_count == 2000
        assert orders.column("status").distinct_count == 4
        assert orders.quality_score is not None
        assert orders.freshness["row_count"] == 2000
        glossary = app.run("glossary")
        assert glossary["glossary_terms"] > 10
        assert glossary["examples_by_table"]
        summary = app.run("all")
        assert summary["tables"] == 5 and summary["metrics"] >= 3
        assert summary["examples"] >= 5
        with raises(ValueError, "unknown run kind"):
            app.run("bogus")


def test_profiling_never_stores_pii_values_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        customers = app.store.load_catalog().table("customers")
        email = customers.column("email")
        assert email.pii_tag == "email"
        assert email.distinct_values == [] and email.sample_values == []
        assert customers.column("city").distinct_values  # non-PII kept
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, store_pii_values=True)
        app.run("all")
        email = app.store.load_catalog().table("customers").column("email")
        # high cardinality (> cap) still not stored as distinct values
        assert email.distinct_values == []


def test_metadata_rerun_preserves_profiling():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        before = app.store.load_catalog().table("orders")
        assert before.row_count == 2000
        app.run("metadata")  # must not wipe profiling
        after = app.store.load_catalog().table("orders")
        assert after.row_count == 2000
        assert after.column("status").distinct_values


def test_seed_examples_execution_verified_and_replaced():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        seeded = app.store.examples_by_table()
        assert set(seeded) == {"customers", "products", "orders",
                               "order_items", "events"}
        assert all(1 <= n <= app.config.examples_per_table
                   for n in seeded.values())
        # every seeded example actually executes
        for example in app.store.examples():
            if example["source"] == "seed_table":
                app.adapter.execute_readonly(example["sql"], 5, 30)
        count_before = len(app.store.examples())
        app.run("glossary")  # re-seed replaces, does not accumulate
        assert len(app.store.examples()) == count_before


def test_table_example_candidates_shapes():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        orders = app.store.load_catalog().table("orders")
        candidates = pipeline.table_example_candidates(app.adapter, orders)
        questions = [q for q, _sql in candidates]
        assert any("how many rows" in q for q in questions)
        assert all(sql.upper().startswith("SELECT") for _q, sql in candidates)
        # dimension/numeric helpers exclude PKs and ids
        dims = [c.name for c in pipeline._dimension_columns(orders)]
        assert "order_id" not in dims and "customer_id" not in dims
        assert pipeline._quote(app.adapter, "orders") == '"orders"'


def test_refresh_table_column_values_isolated_and_errors():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        result = app.refresh("table", "orders")
        assert result["scope"] == "table" and result["row_count"] == 2000
        result = app.refresh("column", "orders", "status")
        assert result["distinct_count"] == 4
        assert "completed" in result["distinct_values"]
        result = app.refresh("values", "customers", "city")
        assert "Chennai" in result["values"]["city"]
        result = app.refresh("values", "customers")  # all columns
        assert "city" in result["values"]
        with raises(ValueError, "unknown table"):
            app.refresh("table", "nope")
        with raises(ValueError, "unknown column"):
            app.refresh("column", "orders", "nope")
        with raises(ValueError, "needs a column"):
            app.refresh("column", "orders")
        with raises(ValueError, "unknown refresh scope"):
            app.refresh("bogus", "orders")


def test_refresh_picks_up_new_column():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        db_path = app.adapter.path
        conn = sqlite3.connect(db_path)
        conn.execute("ALTER TABLE customers ADD COLUMN loyalty_tier TEXT")
        conn.execute("UPDATE customers SET loyalty_tier = 'gold'")
        conn.commit(); conn.close()
        result = app.refresh("table", "customers")
        assert result["columns"] == 7
        customers = app.store.load_catalog().table("customers")
        assert customers.column("loyalty_tier").distinct_values == ["gold"]
        # other tables untouched
        assert app.store.load_catalog().table("orders").row_count == 2000


def test_pipeline_without_metadata_raises_clearly():
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(str(Path(tmp) / "s.db"))
        cfg = make_config(tmp)
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        adapter = SqliteAdapter(db)
        with raises(RuntimeError, "run metadata first"):
            pipeline.refresh_table(adapter, store, cfg, "orders")
        with raises(RuntimeError, "run metadata first"):
            pipeline.run_glossary(store)


if __name__ == "__main__":
    run_tests(globals())
