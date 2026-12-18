#!/usr/bin/env python3
"""QLoRA fine-tuning for QueryMitra (optional, config-gated, needs a GPU).

Workflow:
  1. Collect verified pairs in the app (approved queries / thumbs-up).
  2. querymitra export-sft            # -> data/sft.jsonl
     querymitra export-dpo            # -> data/dpo.jsonl (optional)
  3. pip install "querymitra[finetune]"   # torch/peft/trl/bitsandbytes
  4. python training/train_qlora.py --config config/app.toml [--dpo]
  5. Serve the adapter with vLLM/Ollama and point [llm] model at it —
     config-only change, no code change.

`--check` validates config + datasets with no GPU and no extra deps.
All hyper-parameters come from the [finetune] table in config/app.toml;
CLI flags only override. Nothing about the base model is hardcoded.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

DEFAULTS = {"enabled": False, "base_model": "Qwen/Qwen2.5-Coder-14B-Instruct",
            "output_dir": "data/qlora-out", "dataset": "data/sft.jsonl",
            "dpo_dataset": "data/dpo.jsonl", "epochs": 2,
            "learning_rate": 2e-4, "lora_rank": 16, "max_seq_len": 2048}


def load_settings(config_path: str, overrides: dict) -> dict:
    raw = tomllib.loads(Path(config_path).read_text()) if Path(config_path).exists() else {}
    settings = {**DEFAULTS, **raw.get("finetune", {})}
    settings.update({k: v for k, v in overrides.items() if v is not None})
    return settings


def check(settings: dict) -> list[str]:
    """Return a list of problems (empty = ready to train)."""
    problems = []
    if not settings["enabled"]:
        problems.append("[finetune] enabled = false in config (set true to train)")
    dataset = Path(settings["dataset"])
    if not dataset.exists():
        problems.append(f"SFT dataset not found: {dataset} (run: querymitra export-sft)")
    else:
        rows = [json.loads(l) for l in dataset.read_text().splitlines() if l.strip()]
        if len(rows) < 20:
            problems.append(f"only {len(rows)} SFT rows; collect >=20 verified pairs first")
        if rows and "messages" not in rows[0]:
            problems.append("SFT rows must be chat-format JSONL with a 'messages' key")
    return problems


def train(settings: dict, use_dpo: bool) -> None:
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        sys.exit(f"missing training deps ({exc}); run: pip install \"querymitra[finetune]\"")
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible; QLoRA training needs one (inference does not)")

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        settings["base_model"], quantization_config=quant, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(settings["base_model"])
    lora = LoraConfig(r=int(settings["lora_rank"]), lora_alpha=2 * int(settings["lora_rank"]),
                      lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    common = dict(output_dir=settings["output_dir"],
                  num_train_epochs=float(settings["epochs"]),
                  learning_rate=float(settings["learning_rate"]),
                  per_device_train_batch_size=2, gradient_accumulation_steps=8,
                  logging_steps=10, save_strategy="epoch", bf16=True,
                  report_to=[])
    if use_dpo:
        dataset = load_dataset("json", data_files=settings["dpo_dataset"], split="train")
        trainer = DPOTrainer(model=model, args=DPOConfig(**common), train_dataset=dataset,
                             processing_class=tokenizer, peft_config=lora)
    else:
        dataset = load_dataset("json", data_files=settings["dataset"], split="train")
        trainer = SFTTrainer(
            model=model, train_dataset=dataset, processing_class=tokenizer,
            peft_config=lora,
            args=SFTConfig(max_length=int(settings["max_seq_len"]), **common))
    trainer.train()
    trainer.save_model(settings["output_dir"])
    tokenizer.save_pretrained(settings["output_dir"])
    print(f"adapter saved to {settings['output_dir']}")
    print("Serve it (vLLM --enable-lora, or merge + GGUF for Ollama), then set "
          "[llm] model in config/app.toml to the served name.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/app.toml")
    parser.add_argument("--check", action="store_true", help="validate only, no training")
    parser.add_argument("--dpo", action="store_true", help="DPO on preference pairs")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    settings = load_settings(args.config, {"base_model": args.base_model,
                                           "dataset": args.dataset,
                                           "output_dir": args.output_dir})
    problems = check(settings)
    if args.check:
        print(json.dumps({"settings": settings, "problems": problems}, indent=2))
        return 1 if problems else 0
    if problems:
        sys.exit("not ready to train:\n- " + "\n- ".join(problems))
    train(settings, use_dpo=args.dpo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
