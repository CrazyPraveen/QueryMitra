import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.adapters.mock_llm import MockLlmProvider
from querymitra.config import load_config
from querymitra.domain.models import Intent, SqlResult

ROOT = Path(__file__).parents[1]


def test_config_loads_and_model_is_config_only():
    cfg = load_config(ROOT / "config" / "app.toml")
    assert cfg.llm.model == "qwen2.5-coder:14b"
    os.environ["QM_LLM_MODEL"] = "qwen2.5-coder:7b"   # swap model: env/config only
    try:
        assert load_config(ROOT / "config" / "app.toml").llm.model == "qwen2.5-coder:7b"
    finally:
        del os.environ["QM_LLM_MODEL"]


def test_mock_llm_returns_valid_structured_result():
    prompt = "SCHEMA:\nTABLE customers (customer_id INTEGER; city TEXT)\n\nQUESTION: how many customers?"
    result = MockLlmProvider().generate_sql("sys", prompt)
    assert result.intent is Intent.ANSWER
    assert result.sql.upper().startswith("SELECT COUNT")


def test_guardrail_rejects_writes():
    bad = SqlResult(intent=Intent.SQL_ONLY, sql="DROP TABLE customers",
                    explanation="x", confidence=0.5)
    try:
        bad.validate()
        raise AssertionError("write query was not rejected")
    except ValueError:
        pass


if __name__ == "__main__":
    test_config_loads_and_model_is_config_only()
    test_mock_llm_returns_valid_structured_result()
    test_guardrail_rejects_writes()
    print("all skeleton tests passed")
