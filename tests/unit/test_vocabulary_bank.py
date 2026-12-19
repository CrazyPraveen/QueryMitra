"""Universal vocabulary bank: 45 categories, deduped, wired."""
import sys
import tomllib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from _oa_helpers import run_tests
ROOT = Path(__file__).resolve().parents[2]

def test_vocabulary_bank_categories():
    cfg = tomllib.loads((ROOT / "config" / "understanding.toml").read_text())
    bank = cfg["vocabulary_bank"]
    assert len(bank) >= 40, len(bank)
    total = sum(len(v) for v in bank.values())
    assert total >= 500, total
    for cat in ("request", "count", "sum", "median", "percentile",
                "negation", "boolean", "nulls", "join_types",
                "cohort", "ratios", "growth", "data_quality",
                "metadata", "security", "tamil", "tanglish", "hindi",
                "hinglish"):
        assert bank[cat], cat
        assert len(bank[cat]) == len({w.lower() for w in bank[cat]})
    assert cfg["universal_understanding"]["never_invert_negation"]

def test_vocabulary_bank_wired():
    from ocientai.services.understanding_config import load_understanding_config
    cfg = load_understanding_config()
    assert "exclude" in cfg.vocab("exclude")
    assert cfg.vocabulary_bank()["hinglish"]

if __name__ == "__main__":
    run_tests(globals())
