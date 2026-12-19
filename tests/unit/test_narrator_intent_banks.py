"""Narrator 500+ variants + intent patterns + config audit."""
import sys
import tomllib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from _oa_helpers import run_tests
ROOT = Path(__file__).resolve().parents[2]

def test_narrator_bank_500_plus():
    cfg = tomllib.loads((ROOT / "config" / "narrator.toml").read_text())
    bank = cfg["bank"]
    total = sum(len(v) for v in bank.values())
    assert total >= 500, total
    for cat in ("top", "bottom", "anomaly", "trend", "concentration",
                "compare", "forecast", "empty", "stable", "spread",
                "growth", "decline", "followup"):
        assert bank[cat], cat
    for key in ("stable_cv_ratio", "forecast_min_points",
                "growth_min_pct", "empty_suggest_filters"):
        assert key in cfg["thresholds"]

def test_narrate_new_insight_types():
    from ocientai.services.insights import narrate
    out = narrate(["city", "count"], [["A", 100], ["B", 50], ["C", 10]])
    assert len(out["insights"]) >= 3 and len(out["followups"]) >= 4
    empty = narrate(["city", "count"], [])
    assert empty["insights"] and empty["followups"]
    trend = narrate(["period", "total"],
                    [[f"2026-{i:02d}", 100 + i * 10] for i in range(1, 7)])
    assert trend["insights"]

def test_intent_patterns_new_categories():
    from ocientai.services.chat import route_intent
    assert route_intent("forecast revenue next month").value == "forecast"
    assert route_intent("any anomalies in revenue").value == "anomaly"
    assert route_intent("give me a report").value == "report"
    assert route_intent("duplicate customers check").value == "data_quality"
    cfg = tomllib.loads((ROOT / "config" / "intent.toml").read_text())
    assert len(cfg["phrase_examples"]) >= 800

def test_config_audit_sections():
    chart = tomllib.loads((ROOT / "config" / "chart.toml").read_text())
    for key in ("area_words", "scatter_words", "heatmap_words",
                "funnel_words"):
        assert chart["recommender"][key]
    syn = tomllib.loads((ROOT / "config" / "synonyms.toml").read_text())
    assert syn["transliteration"]["illaama"] == "excluding"
    ui = tomllib.loads((ROOT / "config" / "ui.toml").read_text())
    assert ui["text"]["write_blocked"]
    und = tomllib.loads((ROOT / "config" / "understanding.toml").read_text())
    assert und["vocabulary"]["forecast_words"]
    prompts = tomllib.loads((ROOT / "config" / "prompts.toml").read_text())
    assert "NOT IN" in prompts["llm"]["system_prompt"]

if __name__ == "__main__":
    run_tests(globals())
