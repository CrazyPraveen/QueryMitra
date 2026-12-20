"""config/tuning.toml: moved thresholds/cues, validated, defaults identical."""
import tomllib
from pathlib import Path

from ocientai.services.rules_config import load_rules
from ocientai.services.tuning import tune, tune_dict, tune_list

ROOT = Path(__file__).resolve().parents[2]
import sys; sys.path.insert(0, str(ROOT / "tests"))
from _oa_helpers import run_tests


def test_tuning_file_parses_and_covers_sections():
    raw = tomllib.loads((ROOT / "config" / "tuning.toml").read_text())
    for section in ("retrieval", "scope", "confidence", "forecast",
                    "privacy", "feedback", "cost", "suggestions",
                    "planner", "tokens", "tenants", "history", "mock",
                    "pipeline", "bench", "sketches", "security",
                    "export", "cache", "automation", "adapters"):
        assert section in raw, section


def test_tune_defaults_match_previous_hardcoded_values():
    assert tune("retrieval", "bm25_k1", 1.5) == 1.5
    assert tune("scope", "default_threshold", 0.2) == 0.2
    assert tune("confidence", "weight_model", 0.35) == 0.35
    assert tune("forecast", "anomaly_zscore", 1.8) == 1.8
    assert tune("suggestions", "default_limit", 8) == 8
    assert tune_list("sketches", "quantiles", []) == [0.5, 0.9, 0.95, 0.99]
    assert tune_dict("scope", "stem_variants", {})["monthly"] == "month"
    # absent key falls back to in-code default
    assert tune("retrieval", "no_such_key", 42) == 42


def test_tuning_regex_patterns_compile_via_rules_validation():
    rules = load_rules("tuning")
    assert "injection_pattern" in rules["privacy"]
    assert "complex_pattern" in rules["planner"]


def test_wired_modules_read_config_values():
    from ocientai.services import future, retrieval, suggestions, tokens
    assert "the" in retrieval.STOP
    assert suggestions.GENERIC[0] == "What tables are available?"
    assert tokens.DEFAULT_BUDGETS["schema"] == 0.45
    out = future.calibrated_confidence(1.0, executed=True, rows=3)
    assert 0.0 < out["score"] <= 1.0


if __name__ == "__main__":
    run_tests(globals())
