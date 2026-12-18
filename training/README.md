# QueryMitra fine-tuning kit (QLoRA, optional)

Fine-tune only after real usage: RAG + glossary + few-shot first, then train
on your own verified queries. Everything is config-driven (`[finetune]` in
`config/app.toml`); the base model is never hardcoded.

## 0. Synthetic seed dataset (Phase 1, no GPU)
```bash
make synth   # -> training/data/synth_train.jsonl + synth_val.jsonl + synth_dpo.jsonl
python training/train_qlora.py --check --dataset training/data/synth_train.jsonl
```
Execution-verified synthetic pairs (see MODEL_PLAN.md). Mix with real
verified pairs below before trusting a fine-tune.

## 1. Export datasets (no GPU, no extra deps)

```bash
querymitra export-sft     # approved queries  -> data/sft.jsonl
querymitra export-dpo     # thumbs up/down pairs -> data/dpo.jsonl
python training/train_qlora.py --check   # validate config + datasets
```

## 2. Train (GPU required)

```bash
pip install "querymitra[finetune]"
# set [finetune] enabled = true in config/app.toml
python training/train_qlora.py --config config/app.toml          # SFT
python training/train_qlora.py --config config/app.toml --dpo    # then DPO
```

QLoRA: 4-bit NF4 base + LoRA adapters (rank from config), bf16 compute.
A 14B base trains on a single 24 GB GPU; 7B on 16 GB.

## 3. Serve the adapter — config-only switch

- **vLLM:** `vllm serve <base> --enable-lora --lora-modules querymitra=data/qlora-out`,
  then set `[llm] provider = "openai_compatible"`, `model = "querymitra"`.
- **Ollama:** merge the adapter into the base, convert to GGUF
  (llama.cpp `convert_hf_to_gguf.py`), `ollama create querymitra -f Modelfile`,
  then set `[llm] model = "querymitra"`.

## 4. Verify before trusting it

```bash
querymitra eval    # execution accuracy must beat the base model
```

Keep the base model in config until the fine-tune wins on the golden set.

## Continuous training (small model, one command)
```bash
make retrain                 # dataset version -> QLoRA -> eval gate -> promote/keep
querymitra model-status      # versions + current
querymitra model-rollback    # previous promoted version
```
Base model is `[finetune] base_model` in config (3B default, 7B stretch);
thresholds/weights are `[training_loop]`. See MODEL_PLAN.md.
