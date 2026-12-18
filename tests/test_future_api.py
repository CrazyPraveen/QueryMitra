import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.config import load_config
from querymitra.mcp_server import handle
from querymitra.services.store import Store
from querymitra.services.watcher import check_anomalies

ROOT = Path(__file__).parents[1]


class FakeAdapter:
    name = "sqlite"
    dialect = "sqlite"

    def __init__(self, value):
        self.value = value

    def execute_readonly(self, sql, row_limit, timeout):
        return ["value"], [(self.value,)]


def test_anomaly_watcher_alerts_and_baseline():
    cfg = load_config(ROOT / "config" / "app.toml")
    store = Store(":memory:")
    store.save_metrics([{"name": "revenue", "expression": "SUM(orders.total_amount)",
                         "table": "orders", "source": "auto"}])
    first = check_anomalies(FakeAdapter(100.0), store, cfg)
    assert first["baseline_updated"] and not first["alerts"]
    second = check_anomalies(FakeAdapter(160.0), store, cfg)
    assert second["alerts"] and second["alerts"][0]["change_pct"] == 60.0
    assert store.alerts() and store.alerts()[0]["metric"] == "revenue"


def test_mcp_protocol():
    init = handle(None, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "querymitra"
    tools = handle(None, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in tools["result"]["tools"]]
    assert {"ask", "run_metadata", "glossary", "metrics"} <= set(names)
    bad = handle(None, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                        "params": {"name": "nope", "arguments": {}}})
    assert "error" in bad
    assert handle(None, {"method": "notifications/initialized"}) is None


def test_chat_response_has_provenance_and_cost():
    from querymitra.api.server import App
    from querymitra.services.sample import create_sample_db
    import tempfile, os
    tmp = tempfile.mkdtemp()
    cfg = load_config(ROOT / "config" / "app.toml")
    cfg = cfg.__class__(**{**cfg.__dict__,
                           "store_path": os.path.join(tmp, "store.db")})
    # force mock LLM for determinism
    object.__setattr__(cfg.llm, "provider", "mock")
    db = create_sample_db(os.path.join(tmp, "sample.db"))
    app = App(cfg, db)
    app.run("all")
    out = app.engine.ask("how many customers?")
    assert out["provenance"]["source_tables"] == ["customers"]
    assert out["provenance"]["catalog_version"] >= 1
    assert out["cost"]["tokens"] >= 0 and "estimated_co2_grams" in out["cost"]
    assert out["calibrated_confidence"]["score"] > 0
    assert "canary" in out


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("future api tests passed")
