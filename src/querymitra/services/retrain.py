"""Continuous-training loop for the specialised QueryMitra model.

One command (`querymitra retrain`) runs the whole cycle:

  feedback/approved queries + synthetic data
    -> versioned merged dataset (dedup, manifest with content hash)
    -> QLoRA retrain (training/train_qlora.py; skipped cleanly with no GPU)
    -> eval gate vs the currently promoted model
    -> promote ONLY if execution accuracy improves; else keep current
    -> model registry with version history + one-command rollback

Switching base model (3B -> 7B stretch) = change [finetune] base_model in
config and rerun. Nothing here hardcodes a model, path or threshold.
"""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from querymitra.services import finetune, synthdata

DEFAULTS = {"registry_dir": "data/model-versions", "min_improvement": 0.01,
            "min_new_examples": 20, "keep_versions": 5,
            "synthetic_weight": 1, "feedback_weight": 3,
            "eval_dataset": "training/data/synth_val.jsonl"}


def _settings(config) -> dict:
    return {**DEFAULTS, **(getattr(config, "training_loop", None) or {})}


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _row_key(row: dict) -> str:
    msgs = row.get("messages", [])
    text = "|".join(m.get("content", "") for m in msgs[1:]) if len(msgs) > 1 else json.dumps(row)
    return hashlib.sha1(text.encode()).hexdigest()


def build_dataset_version(config, store, db_path: str) -> dict:
    """Merge synthetic + approved/feedback SFT rows into a versioned dataset.

    Feedback rows are up-weighted by repetition (config feedback_weight):
    real verified queries matter more than synthetic ones.
    """
    settings = _settings(config)
    registry = Path(settings["registry_dir"])
    registry.mkdir(parents=True, exist_ok=True)
    # 1. regenerate synthetic data (deterministic, execution-filtered)
    synth_stats = synthdata.generate_dataset(db_path, "training/data")
    synth_rows = _read_jsonl(Path("training/data/synth_train.jsonl"))
    # 2. real approved/feedback pairs from the store
    feedback_path = registry / "_feedback_sft.jsonl"
    finetune.export_sft_dataset(store, str(feedback_path))
    feedback_rows = _read_jsonl(feedback_path)
    # 3. merge + dedup (feedback wins on duplicates)
    merged: dict[str, dict] = {}
    for row in synth_rows * int(settings["synthetic_weight"]):
        merged.setdefault(_row_key(row), row)
    for row in feedback_rows:
        merged[_row_key(row)] = row
    rows = list(merged.values())
    for row in feedback_rows:  # up-weight real data
        rows.extend([row] * max(0, int(settings["feedback_weight"]) - 1))
    digest = hashlib.sha1(
        "".join(sorted(_row_key(r) for r in rows)).encode()).hexdigest()[:12]
    version = f"dataset-{digest}"
    out_dir = registry / version
    out_dir.mkdir(exist_ok=True)
    dataset_path = out_dir / "train.jsonl"
    dataset_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"dataset_version": version, "created_at": _now(),
                "rows": len(rows), "synthetic_rows": len(synth_rows),
                "feedback_rows": len(feedback_rows),
                "synthetic_execution_filter": synth_stats["execution_filter"],
                "base_model": (config.finetune or {}).get("base_model", ""),
                "path": str(dataset_path)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def eval_gate(candidate_accuracy: float, current_accuracy: float | None,
              min_improvement: float) -> dict:
    """Promote only on a real improvement; first model promotes by default."""
    if current_accuracy is None:
        return {"promote": True, "reason": "no current model; first promotion"}
    delta = round(candidate_accuracy - current_accuracy, 4)
    promote = delta >= min_improvement
    return {"promote": promote, "delta": delta,
            "reason": (f"execution accuracy {current_accuracy:.3f} -> "
                       f"{candidate_accuracy:.3f} (delta {delta:+.3f}, "
                       f"required >= {min_improvement})")}


class ModelRegistry:
    """Versioned model registry: history, current pointer, rollback."""

    def __init__(self, registry_dir: str):
        self.dir = Path(registry_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "registry.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() \
            else {"current": None, "versions": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2))

    def current(self) -> dict | None:
        return next((v for v in self.data["versions"]
                     if v["version"] == self.data["current"]), None)

    def register(self, entry: dict, promote: bool, keep_versions: int = 5) -> dict:
        entry = {**entry, "registered_at": _now(), "promoted": promote}
        self.data["versions"].append(entry)
        if promote:
            self.data["current"] = entry["version"]
        # prune old non-current versions beyond the keep limit (metadata only)
        excess = len(self.data["versions"]) - keep_versions
        if excess > 0:
            kept, removed = [], 0
            for v in self.data["versions"]:
                if removed < excess and v["version"] != self.data["current"]:
                    removed += 1
                    continue
                kept.append(v)
            self.data["versions"] = kept
        self._save()
        return entry

    def rollback(self) -> dict:
        """Point current back to the previous promoted version."""
        promoted = [v for v in self.data["versions"] if v.get("promoted")]
        idx = next((i for i, v in enumerate(promoted)
                    if v["version"] == self.data["current"]), len(promoted))
        if idx == 0:
            return {"rolled_back": False,
                    "reason": "no previous promoted version to roll back to",
                    "current": self.data["current"]}
        previous = promoted[idx - 1]
        self.data["current"] = previous["version"]
        self._save()
        return {"rolled_back": True, "current": previous["version"],
                "base_model": previous.get("base_model", "")}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _train(config, dataset_path: str, output_dir: str, dry_run: bool) -> dict:
    if dry_run:
        return {"trained": False, "reason": "dry-run: training skipped"}
    cmd = [sys.executable, "training/train_qlora.py", "--config", "config/app.toml",
           "--dataset", dataset_path, "--output-dir", output_dir]
    base = (config.finetune or {}).get("base_model")
    if base:
        cmd += ["--base-model", base]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return {"trained": False,
                "reason": (result.stderr or result.stdout).strip()[-500:]}
    return {"trained": True, "output_dir": output_dir}


def run_retrain(config, store, db_path: str, dry_run: bool = False,
                candidate_accuracy: float | None = None,
                current_accuracy: float | None = None) -> dict:
    """Full loop. Accuracies are injectable for tests; in production the
    caller evaluates candidate/current via `querymitra eval` against each
    served model and passes the execution accuracies in."""
    settings = _settings(config)
    manifest = build_dataset_version(config, store, db_path)
    registry = ModelRegistry(settings["registry_dir"])
    current = registry.current()
    version = f"model-{manifest['dataset_version'].split('-', 1)[1]}"
    output_dir = str(Path(settings["registry_dir"]) / version)
    training = _train(config, manifest["path"], output_dir, dry_run)
    if candidate_accuracy is None:
        candidate_accuracy = 0.0 if not training["trained"] else None
    gate = eval_gate(candidate_accuracy or 0.0,
                     current_accuracy if current_accuracy is not None
                     else (current or {}).get("execution_accuracy"),
                     float(settings["min_improvement"]))
    promote = bool(training["trained"] and gate["promote"])
    entry = registry.register(
        {"version": version, "dataset_version": manifest["dataset_version"],
         "base_model": manifest["base_model"], "rows": manifest["rows"],
         "execution_accuracy": candidate_accuracy, "gate": gate,
         "training": training, "output_dir": output_dir},
        promote=promote, keep_versions=int(settings["keep_versions"]))
    return {"dataset": manifest, "training": training, "gate": gate,
            "promoted": promote, "version": entry["version"],
            "current": registry.data["current"],
            "next_step": ("point [llm] model at the promoted adapter and serve it"
                          if promote else
                          "current model kept; collect more feedback or improve data")}
