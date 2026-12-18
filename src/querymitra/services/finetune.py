"""Fine-tuning kit: export verified pairs as QLoRA SFT JSONL (config-gated, optional)."""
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
