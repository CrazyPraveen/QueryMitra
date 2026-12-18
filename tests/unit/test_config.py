import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import ROOT, env, raises, run_tests
from dataclasses import FrozenInstanceError
from ocientai.config import AppConfig, LlmConfig, load_config

MINIMAL = """
[llm]
provider = "mock"
base_url = "http://localhost:9"
model = "m1"
temperature = 0.5
max_tokens = 64
timeout_seconds = 5
structured_output = false
[llm.router]
model = "router-m"
[database]
default_adapter = "sqlite"
read_only = true
row_limit = 10
[profiling]
distinct_value_cap = 7
[generation]
self_correction_retries = 1
"""


def _write(tmp, text=MINIMAL):
    p = Path(tmp) / "app.toml"; p.write_text(text); return p


def test_load_real_config_types_and_sections():
    with env(OA_LLM_PROVIDER="mock", OA_LLM_MODEL=None, OA_API_KEY=None,
             OA_STORE_PATH=None, OA_EXAMPLES_PER_TABLE=None):
        cfg = load_config(ROOT / "config" / "app.toml")
    assert cfg.llm.provider == "mock" and cfg.llm.router_model
    assert isinstance(cfg.row_limit, int) and cfg.row_limit > 0
    assert isinstance(cfg.llm.temperature, float)
    for section in (cfg.ai, cfg.scope, cfg.guards, cfg.future,
                    cfg.history_mining, cfg.training_loop, cfg.finetune):
        assert isinstance(section, dict) and section
    assert cfg.scope_flag("enabled") is True
    assert cfg.ai_flag("missing", "fallback") == "fallback"
    assert cfg.future_flag("missing") is True  # default True
    assert cfg.guard_flag("huge_table_rows") >= 1


def test_minimal_config_defaults():
    with tempfile.TemporaryDirectory() as tmp:
        with env(OA_LLM_PROVIDER=None, OA_STORE_PATH=None, OA_API_KEY=None):
            cfg = load_config(_write(tmp))
    assert cfg.llm.model == "m1" and cfg.llm.structured_output is False
    assert cfg.store_path == "data/ocientai.db"  # default when no [store]
    assert cfg.server_port == 8765 and cfg.rate_limit_per_minute == 120
    assert cfg.embeddings_enabled is False and cfg.api_key == ""
    assert cfg.top_k_tables == 8 and cfg.examples_per_table == 3
    assert cfg.ai == {} and cfg.ai_flag("anything", 42) == 42


def test_env_overrides_win_over_file():
    with tempfile.TemporaryDirectory() as tmp:
        with env(OA_LLM_PROVIDER="ollama", OA_LLM_MODEL="big:32b",
                 OA_LLM_BASE_URL="http://example.invalid:1",
                 OA_STORE_PATH="/tmp/oa-store.db", OA_API_KEY="sekret",
                 OA_EXAMPLES_PER_TABLE="9"):
            cfg = load_config(_write(tmp))
    assert cfg.llm.provider == "ollama" and cfg.llm.model == "big:32b"
    assert cfg.llm.base_url.endswith(":1") and cfg.store_path == "/tmp/oa-store.db"
    assert cfg.api_key == "sekret" and cfg.examples_per_table == 9


def test_unknown_provider_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        with env(OA_LLM_PROVIDER="bogus"):
            with raises(ValueError, "unknown llm provider"):
                load_config(_write(tmp))
        bad = MINIMAL.replace('"mock"', '"nope"')
        with env(OA_LLM_PROVIDER=None):
            with raises(ValueError, "unknown llm provider"):
                load_config(_write(tmp, bad))


def test_missing_file_and_missing_keys_raise():
    with raises((FileNotFoundError, OSError)):
        load_config("/nonexistent/definitely/app.toml")
    with tempfile.TemporaryDirectory() as tmp:
        with env(OA_LLM_PROVIDER=None):
            with raises(KeyError):
                load_config(_write(tmp, "[llm]\nprovider='mock'\n"))


def test_config_is_frozen_and_flag_helpers():
    cfg = AppConfig(llm=LlmConfig("mock", "u", "m", 0.0, 1, 1, True, "r"),
                    default_adapter="sqlite", read_only=True, row_limit=5,
                    distinct_value_cap=3, self_correction_retries=0,
                    ai={"x": 1}, scope={"enabled": False}, guards={}, future=None)
    with raises(FrozenInstanceError):
        cfg.row_limit = 99
    assert cfg.ai_flag("x") == 1 and cfg.scope_flag("enabled") is False
    assert cfg.future_flag("whatever", "d") == "d"
    assert cfg.guard_flag("whatever") is True


def test_legacy_qm_env_fallback_and_oa_precedence():
    # Pre-rename QM_* vars still work; OA_* wins when both are set.
    with env(QM_LLM_MODEL="legacy-model", OA_LLM_MODEL=None):
        assert load_config(ROOT / "config" / "app.toml").llm.model == "legacy-model"
    with env(QM_LLM_MODEL="legacy-model", OA_LLM_MODEL="new-model"):
        assert load_config(ROOT / "config" / "app.toml").llm.model == "new-model"


if __name__ == "__main__":
    run_tests(globals())
