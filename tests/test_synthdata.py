"""Synthetic dataset tests: generation, execution filter, split, SFT shape."""
import json
import random
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from querymitra.adapters.llm_common import parse_structured
from querymitra.services import synthdata
from querymitra.services.sample import create_sample_db
from querymitra.services.guardrails import validate_sql


def _dataset(tmp):
    db = create_sample_db(str(Path(tmp) / "sample.db"))
    stats = synthdata.generate_dataset(db, str(Path(tmp) / "out"), seed=42)
    return db, stats, Path(tmp) / "out"


def test_generation_and_execution_filter():
    with tempfile.TemporaryDirectory() as tmp:
        db, stats, out = _dataset(tmp)
        filt = stats["execution_filter"]
        assert filt["kept"] > 500 and filt["kept"] / filt["candidates"] > 0.9
        assert stats["train"]["rows"] > stats["val"]["rows"] > 0
        assert set(stats["train"]["by_intent"]) >= {
            "sql_only", "answer", "chart", "table", "clarify"}
        assert stats["dpo_pairs"] > 50
        # every kept SQL really runs read-only against the sample DB
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for line in (out / "synth_train.jsonl").read_text().splitlines()[:60]:
            assistant = json.loads(json.loads(line)["messages"][2]["content"])
            if assistant["sql"]:
                assert conn.execute(validate_sql(assistant["sql"])).fetchone() is not None


def test_sft_shape_matches_training_script():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, out = _dataset(tmp)
        row = json.loads((out / "synth_train.jsonl").read_text().splitlines()[0])
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert "SCHEMA:" in row["messages"][1]["content"]
        assert "QUESTION:" in row["messages"][1]["content"]
        result = parse_structured(row["messages"][2]["content"])  # strict JSON
        assert result.intent.value in ("sql_only", "answer", "chart", "table", "clarify")
        dpo = json.loads((out / "synth_dpo.jsonl").read_text().splitlines()[0])
        assert dpo["chosen"][0]["content"] != dpo["rejected"][0]["content"]


def test_filter_rejects_bad_sql_and_split_is_stratified():
    with tempfile.TemporaryDirectory() as tmp:
        db = create_sample_db(str(Path(tmp) / "sample.db"))
        bad = [synthdata.Example("drop it", "answer", "DROP TABLE orders", "", "x"),
               synthdata.Example("empty", "answer",
                                 "SELECT * FROM customers WHERE city = 'Nowhere'", "", "x"),
               synthdata.Example("ok", "answer", "SELECT COUNT(*) FROM orders", "", "x")]
        kept, stats = synthdata.execution_filter(bad, db)
        assert [e.question for e in kept] == ["ok"]
        assert stats["rejected"] == {"guardrail_reject": 1, "empty_result": 1}
        catalog = synthdata.build_catalog(db)
        assert catalog.table("orders").time_key == "order_ts"
        assert catalog.table("orders").clustering_key == ["customer_id"]
        cands = synthdata.apply_intents(
            synthdata.generate_candidates(catalog, random.Random(1)), random.Random(1))
        train, val = synthdata.split_dataset(cands, seed=1)
        assert train and val
        assert not ({e.question for e in train} & {e.question for e in val})


if __name__ == "__main__":
    test_generation_and_execution_filter()
    test_sft_shape_matches_training_script()
    test_filter_rejects_bad_sql_and_split_is_stratified()
    print("synthdata tests passed")
