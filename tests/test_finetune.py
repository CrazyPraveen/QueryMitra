"""Fine-tuning kit tests: SFT/DPO export + train script --check (no GPU)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.services import finetune
from querymitra.services.store import Store

ROOT = Path(__file__).parents[1]


def _store(tmp):
    store = Store(str(Path(tmp) / "store.db"))
    store.add_example("how many orders?", "SELECT COUNT(*) FROM orders")
    store.add_feedback("orders by status", "SELECT status, COUNT(*) FROM orders GROUP BY status", 1)
    store.add_feedback("orders by status", "SELECT * FROM orders", -1)
    store.add_feedback("only positive", "SELECT 1", 1)
    return store


def test_sft_and_dpo_export():
    with tempfile.TemporaryDirectory() as tmp:
        store = _store(tmp)
        sft = str(Path(tmp) / "sft.jsonl")
        assert finetune.export_sft_dataset(store, sft) >= 1
        row = json.loads(Path(sft).read_text().splitlines()[0])
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert json.loads(row["messages"][2]["content"])["sql"]

        dpo = str(Path(tmp) / "dpo.jsonl")
        assert finetune.export_dpo_dataset(store, dpo) == 1  # only the paired question
        pair = json.loads(Path(dpo).read_text().splitlines()[0])
        assert "GROUP BY" in pair["chosen"][0]["content"]
        assert "SELECT *" in pair["rejected"][0]["content"]
        assert finetune.dataset_stats(dpo)["rows"] == 1


def test_train_script_check_mode():
    result = subprocess.run(
        [sys.executable, str(ROOT / "training" / "train_qlora.py"), "--check",
         "--config", str(ROOT / "config" / "app.toml")],
        capture_output=True, text=True, cwd=ROOT)
    payload = json.loads(result.stdout)
    assert payload["settings"]["base_model"]          # config-driven, not hardcoded
    assert any("enabled" in p for p in payload["problems"])  # opt-in gate works


if __name__ == "__main__":
    test_sft_and_dpo_export()
    test_train_script_check_mode()
    print("finetune tests passed")
