"""OA_LLM_ONLY ablation: LLM + catalog schema + guardrails only.

Default off must leave the full rule pipeline (and mock mode)
untouched; on must bypass understanding/scope/few-shot/glossary/
planner/cache/metadata rules while keeping read-only guardrails and
slot validation against the LLM's own declared understanding.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import env, make_app, make_config, run_tests
from ocientai.config import llm_only_from_env, load_config
from ocientai.domain.models import Intent, SqlResult


class FakeLlm:
    """Structured-output LLM stand-in recording every prompt."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate_sql(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.result


def _count_result():
    return SqlResult(
        intent=Intent.ANSWER,
        sql="SELECT COUNT(*) AS count FROM customers",
        explanation="count customers", confidence=0.9,
        understanding={"operation": "count",
                       "entity_table": "customers",
                       "filters": []})


def test_env_parsing_and_default_off():
    with env(OA_LLM_ONLY=None):
        assert llm_only_from_env(False) is False
        assert llm_only_from_env(True) is True
        config = load_config(Path(__file__).resolve().parents[2]
                             / "config" / "app.toml")
        assert config.llm_only is False
    with env(OA_LLM_ONLY="1"):
        assert llm_only_from_env(False) is True
    with env(OA_LLM_ONLY="0"):
        assert llm_only_from_env(True) is False
    with env(OA_LLM_ONLY="true"):
        assert llm_only_from_env(False) is True


def test_default_off_mock_unaffected():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask("how many customers are there?")
        assert out["llm_only"] is False and out["mode"] == "full"
        assert out["sql"] and "COUNT" in out["sql"].upper()
        assert out["rows"] and out["live"] is True
        # scope rule still active by default
        out = app.engine.ask("what is the weather today?")
        assert out["scope"] == "out_of_scope" and out["sql"] is None
        health = app.health()
        assert health["llm_only"] is False and health["mode"] == "full"


def test_llm_only_prompt_is_schema_only():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        fake = FakeLlm(_count_result())
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("how many customers are there?")
            health = app.health()
        assert out["llm_only"] is True
        assert out["mode"] == "llm_only_ablation"
        assert out["route"] == "llm_only"
        assert out["rows"] and out["live"] is True
        assert len(fake.calls) == 1  # single-shot, no rule feedback
        system, user = fake.calls[0]
        assert "text-to-SQL" in system
        assert "SCHEMA:" in user and "TABLE customers" in user
        assert "QUESTION: how many customers" in user
        for banned in ("UNDERSTANDING", "EXAMPLE Q", "GLOSSARY",
                       "GROUNDED VALUES", "INTENT:"):
            assert banned not in user, banned
        assert health["llm_only"] is True
        assert health["mode"] == "llm_only_ablation"


def test_llm_only_bypasses_scope_and_metadata_rules():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        fake = FakeLlm(SqlResult(
            intent=Intent.CLARIFY, sql=None,
            explanation="Unrelated to the schema.", confidence=0.9,
            understanding={}))
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            # scope guard would reject this without calling the LLM;
            # ablation must let the LLM itself clarify
            out = app.engine.ask("what is the weather today?")
            assert len(fake.calls) == 1
            assert out["intent"] == "clarify" and out["sql"] is None
            # metadata answered from catalog without requiring SQL
            out = app.engine.ask("what tables do you have?")
            assert len(fake.calls) == 2
            assert out["intent"] == "metadata_question"
            assert "customers" in out["answer"]


def test_llm_only_guardrails_still_block_writes():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        fake = FakeLlm(SqlResult(
            intent=Intent.ANSWER,
            sql="DELETE FROM customers WHERE city = 'Chennai'",
            explanation="delete", confidence=0.99,
            understanding={"operation": "list",
                           "entity_table": "customers",
                           "filters": []}))
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("delete customers in Chennai")
        assert out["sql"] is None and out["rows"] == []
        assert out["live"] is False
        assert len(fake.calls) == 1  # blocked, not retried into a fix
        # data untouched
        out2 = app.engine.ask("how many customers are there?")
        assert out2["rows"][0][0] > 0


def test_llm_only_slot_gate_uses_declared_slots():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        # LLM declares a city grouping its SQL does not contain
        fake = FakeLlm(SqlResult(
            intent=Intent.ANSWER,
            sql="SELECT COUNT(*) AS count FROM customers",
            explanation="count", confidence=0.9,
            understanding={"operation": "count",
                           "entity_table": "customers",
                           "dimension_table": "customers",
                           "dimension_column": "city",
                           "filters": []}))
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("customers by city")
        assert out["outcome"] == "slot_validation_clarify"
        assert out["sql"] is None and out["live"] is False


def test_llm_only_unknown_declared_ref_fails_gate():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        fake = FakeLlm(SqlResult(
            intent=Intent.ANSWER,
            sql="SELECT COUNT(*) AS count FROM customers",
            explanation="count", confidence=0.9,
            understanding={"operation": "count",
                           "entity_table": "spaceships",
                           "filters": []}))
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("how many spaceships?")
        assert out["outcome"] == "slot_validation_clarify"
        assert out["sql"] is None


def test_llm_only_qualified_declared_refs_and_count_star_pass_gate():
    # Groq-style declared understanding: schema-qualified table,
    # measure_column="*" for COUNT(*), bare dimension column
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        fake = FakeLlm(SqlResult(
            intent=Intent.ANSWER,
            sql="SELECT city, COUNT(*) AS count FROM customers "
                "GROUP BY city",
            explanation="customers by city", confidence=0.9,
            understanding={"operation": "count",
                           "entity_table": "test.customers",
                           "measure_table": "test.customers",
                           "measure_column": "*",
                           "dimension_table": "test.customers",
                           "dimension_column": "city",
                           "filters": []}))
        app.engine.llm = fake
        with env(OA_LLM_ONLY="1"):
            out = app.engine.ask("customers by city")
        assert out["outcome"] != "slot_validation_clarify", out
        assert out["sql"] and out["rows"] and out["live"] is True, out


def test_config_flag_enables_without_env():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True, llm_only=True)
        fake = FakeLlm(_count_result())
        app.engine.llm = fake
        with env(OA_LLM_ONLY=None):
            out = app.engine.ask("how many customers are there?")
        assert out["llm_only"] is True and len(fake.calls) == 1


if __name__ == "__main__":
    run_tests(globals())
