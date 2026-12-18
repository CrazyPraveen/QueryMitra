import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, run_tests
from ocientai.services import retrain
from ocientai.services.store import Store


def test_settings_defaults_and_overrides():
    cfg = make_config()
    object.__setattr__(cfg, "training_loop", {"min_improvement": 0.05})
    settings = retrain._settings(cfg)
    assert settings["min_improvement"] == 0.05
    assert settings["keep_versions"] == retrain.DEFAULTS["keep_versions"]
    object.__setattr__(cfg, "training_loop", None)
    assert retrain._settings(cfg) == retrain.DEFAULTS


def test_eval_gate_promotion_rules():
    first = retrain.eval_gate(0.5, None, 0.01)
    assert first["promote"] is True  # first model promotes by default
    better = retrain.eval_gate(0.90, 0.85, 0.01)
    assert better["promote"] is True and better["delta"] == 0.05
    marginal = retrain.eval_gate(0.855, 0.85, 0.01)
    assert marginal["promote"] is False  # below min improvement
    worse = retrain.eval_gate(0.80, 0.85, 0.01)
    assert worse["promote"] is False and worse["delta"] == -0.05
    exact = retrain.eval_gate(0.86, 0.85, 0.01)
    assert exact["promote"] is True  # >= threshold promotes


def test_registry_register_current_rollback_prune():
    with tempfile.TemporaryDirectory() as tmp:
        registry = retrain.ModelRegistry(str(Path(tmp) / "versions"))
        assert registry.current() is None
        assert registry.rollback()["rolled_back"] is False
        registry.register({"version": "model-a", "base_model": "m1"},
                          promote=True)
        registry.register({"version": "model-b", "base_model": "m2"},
                          promote=True)
        registry.register({"version": "model-c", "base_model": "m3"},
                          promote=False)
        assert registry.current()["version"] == "model-b"
        rolled = registry.rollback()
        assert rolled["rolled_back"] is True and rolled["current"] == "model-a"
        assert registry.rollback()["rolled_back"] is False  # nothing earlier
        # persisted to disk and reloadable
        reloaded = retrain.ModelRegistry(str(Path(tmp) / "versions"))
        assert reloaded.data["current"] == "model-a"
        assert len(reloaded.data["versions"]) == 3
        # pruning keeps at most keep_versions, never the current one
        for i in range(6):
            registry.register({"version": f"model-x{i}"}, promote=False,
                              keep_versions=3)
        assert len(registry.data["versions"]) == 3
        assert registry.current()["version"] == "model-a"


def test_read_jsonl_and_row_key():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rows.jsonl"
        assert retrain._read_jsonl(path) == []  # missing file
        path.write_text('{"a": 1}\n\n{"a": 2}\n')
        assert retrain._read_jsonl(path) == [{"a": 1}, {"a": 2}]
    row = {"messages": [{"role": "system", "content": "sys"},
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "SELECT 1"}]}
    same = {"messages": [{"role": "system", "content": "different sys"},
                         {"role": "user", "content": "q"},
                         {"role": "assistant", "content": "SELECT 1"}]}
    assert retrain._row_key(row) == retrain._row_key(same)  # system ignored
    assert retrain._row_key(row) != retrain._row_key({"messages": []})


def test_train_dry_run_skips_gpu():
    cfg = make_config()
    result = retrain._train(cfg, "data/train.jsonl", "out", dry_run=True)
    assert result == {"trained": False, "reason": "dry-run: training skipped"}


def test_run_retrain_dry_run_gate_keeps_current():
    """Full loop with dataset build stubbed (avoids regenerating training/)."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config(tmp)
        object.__setattr__(cfg, "training_loop", {
            **(cfg.training_loop or {}),
            "registry_dir": str(Path(tmp) / "versions")})
        store = Store(cfg.store_path)
        original = retrain.build_dataset_version
        retrain.build_dataset_version = lambda config, store, db: {
            "dataset_version": "dataset-abc123", "rows": 10,
            "base_model": "m", "path": str(Path(tmp) / "train.jsonl")}
        try:
            result = retrain.run_retrain(cfg, store, "sample.db", dry_run=True,
                                         candidate_accuracy=0.99,
                                         current_accuracy=0.50)
        finally:
            retrain.build_dataset_version = original
        # dry-run training did not train -> never promoted, even if gate passes
        assert result["promoted"] is False
        assert result["gate"]["promote"] is True
        assert result["version"] == "model-abc123"
        assert "current model kept" in result["next_step"]
        registry = retrain.ModelRegistry(str(Path(tmp) / "versions"))
        assert registry.data["current"] is None
        assert len(registry.data["versions"]) == 1


if __name__ == "__main__":
    run_tests(globals())
