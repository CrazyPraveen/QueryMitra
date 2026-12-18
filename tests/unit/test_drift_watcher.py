import json, sqlite3, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests, sample_catalog
from ocientai.domain.catalog import Column, Table
from ocientai.services import drift, watcher


def test_diff_catalogs_no_change_and_none_old():
    cat = sample_catalog()
    diff = drift.diff_catalogs(cat, sample_catalog())
    assert diff["changed"] is False
    diff = drift.diff_catalogs(None, cat)
    assert diff["changed"] is True
    assert set(diff["added_tables"]) == {"customers", "orders", "products"}


def test_diff_catalogs_added_removed_changed():
    old = sample_catalog()
    new = sample_catalog()
    new.tables = [t for t in new.tables if t.name != "products"]
    new.tables.append(Table("events", columns=[Column("event_id", "INTEGER")]))
    new.table("orders").columns.append(Column("discount", "REAL"))
    new.table("customers").columns = [
        c for c in new.table("customers").columns if c.name != "segment"]
    new.table("orders").column("status").data_type = "VARCHAR"
    diff = drift.diff_catalogs(old, new)
    assert diff["changed"] is True
    assert diff["added_tables"] == ["events"]
    assert diff["removed_tables"] == ["products"]
    assert diff["added_columns"] == ["orders.discount"]
    assert diff["removed_columns"] == ["customers.segment"]
    assert diff["changed_columns"] == ["orders.status"]


def test_check_drift_clean_then_granular_then_full():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        clean = drift.check_drift(app.adapter, app.store, app.config)
        assert clean["drift"]["changed"] is False and clean["updated"] is False
        conn = sqlite3.connect(app.adapter.path)
        conn.execute("ALTER TABLE orders ADD COLUMN discount REAL DEFAULT 0")
        conn.commit(); conn.close()
        result = drift.check_drift(app.adapter, app.store, app.config)
        assert result["updated"] is True and result["mode"] == "granular"
        assert "orders" in result["refreshed"]["tables"]
        assert app.store.load_catalog().table("orders").column("discount")
        # removal forces a full run
        conn = sqlite3.connect(app.adapter.path)
        conn.execute("DROP TABLE events")
        conn.commit(); conn.close()
        result = drift.check_drift(app.adapter, app.store, app.config)
        assert result["updated"] is True and result["mode"] == "full"
        assert app.store.load_catalog().table("events") is None


def test_check_drift_auto_update_off_and_disabled_flag():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        conn = sqlite3.connect(app.adapter.path)
        conn.execute("ALTER TABLE orders ADD COLUMN note TEXT")
        conn.commit(); conn.close()
        result = drift.check_drift(app.adapter, app.store, app.config,
                                   auto_update=False)
        assert result["drift"]["changed"] is True
        assert result["updated"] is False
        assert app.store.load_catalog().table("orders").column("note") is None


def test_watcher_metric_values_and_baseline_alerts():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        values = watcher.metric_values(app.adapter, app.store, app.config)
        assert values.get("customer_count") == 200.0
        assert values.get("order_count") == 2000.0
        assert values.get("revenue", 0) > 0
        first = watcher.check_anomalies(app.adapter, app.store, app.config)
        assert first["enabled"] and first["baseline_updated"] is True
        assert first["alerts"] == []  # no baseline yet -> no alerts
        # poison the baseline: revenue halves -> alert persisted
        baseline = dict(first["current"])
        baseline["revenue"] = baseline["revenue"] * 2
        app.store.set_preference("metric_baseline", json.dumps(baseline))
        second = watcher.check_anomalies(app.adapter, app.store, app.config)
        assert any(a["metric"] == "revenue" for a in second["alerts"])
        assert app.store.alerts()
        # explicit baseline update resets it
        third = watcher.check_anomalies(app.adapter, app.store, app.config,
                                        update_baseline=True)
        assert third["baseline_updated"] is True


def test_watcher_disabled_by_config():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        object.__setattr__(app.config, "future",
                           {**(app.config.future or {}),
                            "anomaly_watcher": False})
        assert watcher.check_anomalies(app.adapter, app.store,
                                       app.config) == {"enabled": False,
                                                       "alerts": []}


if __name__ == "__main__":
    run_tests(globals())
