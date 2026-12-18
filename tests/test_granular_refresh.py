"""Per-table few-shot seeding + granular table/column/values refresh."""
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
os.environ["QM_LLM_PROVIDER"] = "mock"

from querymitra.api.server import App
from querymitra.config import load_config
from querymitra.services import pipeline
from querymitra.services.drift import check_drift
from querymitra.services.sample import create_sample_db

ROOT = Path(__file__).parents[1]


def make_app(tmp, examples_per_table=None):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    config = load_config(ROOT / "config" / "app.toml")
    object.__setattr__(config, "store_path", str(Path(tmp) / "store.db"))
    if examples_per_table is not None:
        object.__setattr__(config, "examples_per_table", examples_per_table)
    return App(config, db, adapter_name="sqlite"), db


def test_run_all_seeds_examples_per_table():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        summary = app.run("all")
        by_table = summary["examples_by_table"]
        assert set(by_table) == {"customers", "products", "orders",
                                 "order_items", "events"}, by_table
        # config default: 3 verified examples per table
        assert all(n == 3 for n in by_table.values()), by_table
        assert summary["examples"] == 15
        for example in app.store.examples():
            assert example["table"] and example["source"] == "seed_table"
            # every seeded example is execution-verified SQL
            app.adapter.execute_readonly(example["sql"], 5, 30)


def test_examples_per_table_config_and_glossary_reseed():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp, examples_per_table=2)
        app.run("all")
        assert all(n == 2 for n in app.store.examples_by_table().values())
        # feedback examples survive reseeding; seed examples are replaced, not duped
        app.store.add_feedback("my question", "SELECT 1", 1)
        app.run("glossary")
        assert all(n == 2 for n in app.store.examples_by_table().values())
        assert any(e["question"] == "my question" for e in app.store.examples())
        assert len(app.store.examples()) == 11  # 5 tables x 2 + 1 feedback


def test_refresh_table_isolated():
    with tempfile.TemporaryDirectory() as tmp:
        app, db = make_app(tmp)
        app.run("all")
        before = app.store.load_catalog().table("customers").row_count
        conn = sqlite3.connect(db)
        conn.execute("INSERT INTO orders VALUES (99999, 1, '2026-06-01 00:00:00',"
                     " 'completed', 500.0, 'app')")
        conn.execute("INSERT INTO customers VALUES (999, 'New', 'n@x.com',"
                     " 'Chennai', 'retail', '2026-01-01')")
        conn.commit(); conn.close()
        result = app.refresh("table", "orders")
        assert result["row_count"] == 2001 and result["examples_seeded"] == 3
        catalog = app.store.load_catalog()
        assert catalog.table("orders").row_count == 2001
        # other table untouched: customers still shows the old count
        assert catalog.table("customers").row_count == before == 200


def test_refresh_column_and_values_isolated():
    with tempfile.TemporaryDirectory() as tmp:
        app, db = make_app(tmp)
        app.run("all")
        conn = sqlite3.connect(db)
        conn.execute("UPDATE orders SET status='shipped' WHERE order_id=1")
        conn.commit(); conn.close()
        catalog = app.store.load_catalog()
        assert "shipped" not in catalog.table("orders").column("status").distinct_values
        channel_before = list(catalog.table("orders").column("channel").distinct_values)

        result = app.refresh("column", "orders", "status")
        assert "shipped" in result["distinct_values"]
        assert result["distinct_count"] == 5
        catalog = app.store.load_catalog()
        # sibling column untouched
        assert catalog.table("orders").column("channel").distinct_values == channel_before

        # values-only refresh picks up a new channel value, metadata untouched
        conn = sqlite3.connect(db)
        conn.execute("UPDATE orders SET channel='kiosk' WHERE order_id=2")
        conn.commit(); conn.close()
        result = app.refresh("values", "orders", "channel")
        assert "kiosk" in result["values"]["channel"]
        # whole-table values refresh also works
        result = app.refresh("values", "orders")
        assert "status" in result["values"] and "channel" in result["values"]


def test_refresh_unknown_table_or_column():
    with tempfile.TemporaryDirectory() as tmp:
        app, _ = make_app(tmp)
        app.run("all")
        for args in (("table", "nope"), ("column", "orders", "nope"),
                     ("values", "nope", None)):
            try:
                app.refresh(*args)
                raise AssertionError(args)
            except ValueError:
                pass


def test_drift_uses_granular_refresh_for_added_column():
    with tempfile.TemporaryDirectory() as tmp:
        app, db = make_app(tmp)
        app.run("all")
        conn = sqlite3.connect(db)
        conn.execute("ALTER TABLE orders ADD COLUMN coupon TEXT")
        conn.commit(); conn.close()
        result = check_drift(app.adapter, app.store, app.config)
        assert result["updated"] and result["mode"] == "granular", result
        assert result["refreshed"]["tables"] == ["orders"]
        assert app.store.load_catalog().table("orders").column("coupon") is not None


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
    print("all granular-refresh tests passed")
