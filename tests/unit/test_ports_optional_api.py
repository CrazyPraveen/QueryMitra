"""Ports (Protocol shapes) + optional FastAPI layer guard."""
import importlib.util, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, env, raises, run_tests
from ocientai.adapters.mock_llm import MockLlmProvider
from ocientai.adapters.sqlite_db import SqliteAdapter
from ocientai.ports.database import DatabaseAdapter
from ocientai.ports.llm import LlmProvider
from ocientai.services.sample import create_sample_db


def test_ports_describe_adapter_contract():
    for method in ("fetch_catalog", "execute_readonly", "profile_table"):
        assert hasattr(DatabaseAdapter, method)
        assert hasattr(SqliteAdapter, method)
    assert hasattr(LlmProvider, "generate_sql")
    assert hasattr(MockLlmProvider, "generate_sql")


def test_fastapi_layer_optional_dependency_guard():
    from ocientai.api.fastapi_app import create_app
    if importlib.util.find_spec("fastapi") is None:
        # stdlib-only core: importing the module is fine, creating the app
        # fails clearly until the [api] extra is installed
        with raises(ModuleNotFoundError):
            create_app()
        print("note: fastapi not installed; optional-layer guard verified")
        return
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        with env(OA_LLM_PROVIDER="mock",
                 OA_STORE_PATH=str(Path(tmp) / "store.db")):
            api = create_app(db, str(ROOT / "config" / "app.toml"))
        paths = {route.path for route in api.routes}
        assert "/api/health" in paths and "/api/chat" in paths


if __name__ == "__main__":
    run_tests(globals())
