"""Config separation + 500-entry banks + distinct-values regression.

Exact reported question must never return revenue SUM; banks must be
>=500 per category, deduplicated, load fast; tenant override and
validation/hot-reload must work without code changes."""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def test_exact_distinct_question_never_revenue():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        out = app.engine.ask(
            "Total distinct values in customer order table and list out few")
        sql = (out.get("sql") or "").upper()
        assert "SUM(" not in sql, out
        assert "COUNT(DISTINCT" in sql, out
        tables = {row[0] for row in out["rows"]}
        assert tables == {"customers", "orders"}, out["rows"]
        counts = {(row[0], row[1]): row[2] for row in out["rows"]}
        assert counts[("customers", "city")] == 6, counts
        assert counts[("orders", "status")] == 4, counts


def test_config_banks_counts_dedup_load_time():
    from ocientai.services.rules_config import load_rules
    from ocientai.services.understanding_config import (
        load_understanding_config)
    start = time.perf_counter()
    synonyms = load_rules("synonyms")
    bank = synonyms.get("transliteration_bank", {})
    variants = [v for values in bank.values() for v in values]
    assert len(variants) >= 500, len(variants)
    cfg = load_understanding_config()
    phrases = cfg.raw["vocabulary"]["variants"]["phrases"]
    assert len(phrases) >= 500 and len(set(phrases)) == len(phrases)
    intent = load_rules("intent").get("phrase_examples", [])
    assert len(intent) >= 500
    assert len({e["phrase"] for e in intent}) == len(intent)
    prompts = load_rules("prompts").get("examples", [])
    assert len(prompts) >= 500
    seeds = load_rules("seeds").get("metric_patterns", [])
    assert len(seeds) >= 500
    chart = load_rules("chart").get("cases", [])
    assert len(chart) >= 500
    ambiguous = [json.loads(line) for line in
                 (ROOT / "eval" / "questions_ambiguous.jsonl")
                 .read_text().splitlines() if line]
    assert len(ambiguous) >= 500
    questions = [row["question"].lower() for row in ambiguous]
    assert len(set(questions)) == len(questions)
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0, f"config banks load too slow: {elapsed:.2f}s"


def test_tenant_override_and_validation_and_hot_reload(tmp_path=None):
    from ocientai.core.errors import ConfigError
    from ocientai.services.rules_config import load_rules
    from ocientai.services.understanding_config import (
        load_understanding_config)
    tenant_file = ROOT / "config" / "tenants" / "testco.understanding.toml"
    try:
        tenant_file.write_text(
            "[thresholds]\nsample_limit = 3\n"
            "[vocabulary.extra]\ndistinct_words = ['variety']\n")
        cfg = load_understanding_config("testco")
        assert cfg.threshold("sample_limit", 5) == 3
        assert "variety" in cfg.vocab("distinct_words")
        base = load_understanding_config()
        assert base.threshold("sample_limit", 5) == 5
        # hot reload: edit file, next load sees it (mtime-keyed cache)
        time.sleep(0.02)
        tenant_file.write_text("[thresholds]\nsample_limit = 7\n")
        assert load_understanding_config("testco").threshold(
            "sample_limit", 5) == 7
    finally:
        tenant_file.unlink(missing_ok=True)
    bad = ROOT / "config" / "tenants" / "badco.scope.toml"
    try:
        bad.write_text('[x]\nfoo_regex = "([unclosed"\n')
        try:
            load_rules("scope", "badco")
            raise AssertionError("invalid regex config accepted")
        except ConfigError:
            pass
    finally:
        bad.unlink(missing_ok=True)


def test_prompt_example_retrieval_top_k_only():
    from ocientai.adapters.llm_common import prompt_examples
    found = prompt_examples("distinct dimension values in table")
    assert 0 < len(found) <= 3, found


if __name__ == "__main__":
    run_tests(globals())
