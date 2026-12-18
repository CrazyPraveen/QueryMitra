"""Fine-tuning kit: SFT + DPO dataset export from verified/feedback pairs.

Config-gated and optional: training itself lives in training/train_qlora.py
and needs a GPU. Exporting datasets needs neither GPU nor extra deps.
"""
import json
from pathlib import Path

from querymitra.adapters.llm_common import SYSTEM_PROMPT


def export_sft_dataset(store, out_path: str = "data/sft.jsonl") -> int:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    rows = store.examples()
    with open(out_path, "w") as fh:
        for row in rows:
            fh.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"QUESTION: {row['question']}"},
                {"role": "assistant", "content": json.dumps(
                    {"intent": "answer", "sql": row["sql"], "explanation": "",
                     "assumptions": [], "chart": None, "confidence": 0.95})},
            ]}) + "\n")
    return len(rows)


def _assistant_json(sql: str) -> str:
    return json.dumps({"intent": "answer", "sql": sql, "explanation": "",
                       "assumptions": [], "chart": None, "confidence": 0.95})


def export_dpo_dataset(store, out_path: str = "data/dpo.jsonl") -> int:
    """Preference pairs from thumbs up/down on the same question.

    Chosen = highest-rated SQL, rejected = lowest-rated SQL for that
    question. Questions without both a positive and a negative rating are
    skipped — no synthetic negatives, preference data stays honest.
    """
    by_question: dict[str, list[dict]] = {}
    for row in store.feedback_rows():
        if row["sql"]:
            by_question.setdefault(row["question"], []).append(row)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w") as fh:
        for question, rows in by_question.items():
            positives = [r for r in rows if r["rating"] > 0]
            negatives = [r for r in rows if r["rating"] < 0]
            if not positives or not negatives:
                continue
            chosen = max(positives, key=lambda r: r["rating"])["sql"]
            rejected = min(negatives, key=lambda r: r["rating"])["sql"]
            if chosen == rejected:
                continue
            fh.write(json.dumps({
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": f"QUESTION: {question}"}],
                "chosen": [{"role": "assistant", "content": _assistant_json(chosen)}],
                "rejected": [{"role": "assistant", "content": _assistant_json(rejected)}],
            }) + "\n")
            count += 1
    return count


def dataset_stats(path: str) -> dict:
    """Row count + rough token estimate for an exported JSONL dataset."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    chars = sum(len(json.dumps(r)) for r in rows)
    return {"rows": len(rows), "approx_tokens": chars // 4}
