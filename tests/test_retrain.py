"""Continuous-training loop tests: dataset version, eval gate, registry."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.services import retrain
from querymitra.services.sample import create_sample_db
from querymitra.services.store import Store


def _config(tmp):
    return SimpleNamespace(
        finetune={"base_model": "Qwen/Qwen2.5-Coder-3B-Instruct"},
        training_loop={"registry_dir": str(Path(tmp) / "versions"),
                       "min_improvement": 0.01, "feedback_weight": 3,
                       "keep_versions": 5})


def test_eval_gate_promotes_only_on_improvement():
    assert retrain.eval_gate(0.80, None, 0.01)["promote"] is True
    assert retrain.eval_gate(0.85, 0.80, 0.01)["promote"] is True
    assert retrain.eval_gate(0.805, 0.80, 0.01)["promote"] is False
    assert retrain.eval_gate(0.70, 0.80, 0.01)["promote"] is False


def test_registry_promote_and_rollback():
    with tempfile.TemporaryDirectory() as tmp:
        reg = retrain.ModelRegistry(str(Path(tmp) / "versions"))
        reg.register({"version": "model-a", "base_model": "3B"}, promote=True)
        reg.register({"version": "model-b", "base_model": "3B"}, promote=False)
        assert reg.data["current"] == "model-a"          # not promoted, not current
        reg.register({"version": "model-c", "base_model": "7B"}, promote=True)
        assert reg.data["current"] == "model-c"
        out = reg.rollback()
        assert out["rolled_back"] and out["current"] == "model-a"
        assert reg.rollback()["rolled_back"] is False    # nothing earlier


def test_dataset_version_merges_feedback_upweighted():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        store = Store(str(Path(tmp) / "store.db"))
        store.add_example("how many orders?", "SELECT COUNT(*) AS orders FROM orders")
        manifest = retrain.build_dataset_version(_config(tmp), store, db)
        assert manifest["synthetic_rows"] > 500
        assert manifest["feedback_rows"] == 1
        assert manifest["base_model"].endswith("3B-Instruct")
        rows = Path(manifest["path"]).read_text().splitlines()
        assert len(rows) == manifest["rows"] >= manifest["synthetic_rows"] + 2
        # deterministic version for identical inputs
        again = retrain.build_dataset_version(_config(tmp), store, db)
        assert again["dataset_version"] == manifest["dataset_version"]


def test_dry_run_loop_registers_without_promoting():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        store = Store(str(Path(tmp) / "store.db"))
        result = retrain.run_retrain(_config(tmp), store, db, dry_run=True,
                                     candidate_accuracy=0.9, current_accuracy=0.8)
        assert result["training"]["trained"] is False
        assert result["promoted"] is False               # no training, no promotion
        assert result["gate"]["promote"] is True         # gate itself would pass
        registry = json.loads((Path(tmp) / "versions" / "registry.json").read_text())
        assert registry["versions"] and registry["current"] is None


if __name__ == "__main__":
    test_eval_gate_promotes_only_on_improvement()
    test_registry_promote_and_rollback()
    test_dataset_version_merges_feedback_upweighted()
    test_dry_run_loop_registers_without_promoting()
    print("retrain tests passed")
