# QueryMitra specialised model — plan, timeline, cost

Question: can we build an LLM *only* for QueryMitra (text-to-SQL,
Ocient-first), and how long does it take?

**Short answer: yes — by fine-tuning an open model, not from scratch.**
A QLoRA fine-tune of **Qwen2.5-Coder-3B-Instruct** (chosen base;
7B as stretch) on execution-verified synthetic +
real verified pairs is realistic in **days to ~2 weeks** and tens of dollars
of GPU rental. Training a competitive LLM from scratch is **months and
millions of dollars** and would still lose to Qwen on general SQL — not
recommended at any point for this product.

## Phase 1 — done (this commit)
- `src/querymitra/services/synthdata.py`: template families parameterised by
  profiled values (distinct values, ranges) from the sample schema + auto
  glossary; intents sql_only/answer/chart/table/clarify; joins (2–4 tables),
  aggregates, filters, HAVING, CTE/subquery, window, CASE, anti-join;
  Ocient-style TimeKey (`order_ts`/`event_ts`) + Clustering Key
  (`customer_id`) filter patterns; paraphrases via glossary synonyms;
  hard negatives that must return `clarify` instead of guessing.
- Execution filtering: every candidate runs read-only against the sample DB;
  empty/all-null/oversized/chart-misshapen results are rejected.
  Result: **852 candidates → 815 kept (95.7%)**, 736 train / 79 val
  (stratified by intent+family), 200 synthetic DPO hard-negative pairs
  (dropped TimeKey filter / wrong aggregate column / `SELECT *`).
- Output: `training/data/synth_train.jsonl`, `synth_val.jsonl`,
  `synth_dpo.jsonl`, `synth_stats.json` — exact chat format
  `training/train_qlora.py` consumes. Regenerate any time: `make synth`.
- Honest limit: one sample schema teaches *format, intent routing and
  Ocient filter habits* well, but will overfit this schema if used alone.
  It is a seed, not the final dataset.

## Options compared
| Route | Time | Cost (est.) | Hardware | Expected result |
|---|---|---|---|---|
| **QLoRA Qwen2.5-Coder-3B (chosen)** | train 0.5–2 h | ~$2–10 GPU rental | 12–16 GB GPU (RTX 3060/4070, Colab T4/L4) | Fast, tiny GGUF (~2 GB); good on known schemas, weaker on novel joins |
| QLoRA Qwen2.5-Coder-7B (stretch) | train 1–4 h per run | ~$5–25 per run | 16–24 GB GPU (RTX 3090/4090, A10/L4) | Best size/quality; ~4.7 GB Q4 GGUF, runs on a laptop |
| QLoRA Qwen2.5-Coder-14B | train 3–8 h | ~$15–60 per run | 24 GB+ GPU | Marginal gain over 7B for this narrow task; slower serving |
| Full fine-tune 7B | 4–12 h | ~$30–100 | 40–80 GB GPU (A100) | Slightly better than QLoRA, rarely worth it |
| From scratch (even 1B) | months | $100k–millions | GPU cluster + data team | Worse than Qwen; do not do |

Estimates assume ~5–20k SFT rows, 2–3 epochs, seq len 2048, rented cloud
GPU at roughly $0.5–2.5/hour. A owned RTX 3090/4090 makes training free.

## Roadmap
1. **Phase 1 (done, <1 day):** synthetic seed dataset + execution filter +
   DPO negatives + stats, as above.
2. **Phase 2 (2–4 days):** scale data to 5–20k rows — more schemas
   (synthetic schema generator + public Spider/BIRD-style schemas, licence
   permitting), Ocient dialect variants, multi-turn follow-ups; mix in real
   verified pairs from app feedback (`export-sft`/`export-dpo`).
3. **Phase 3 (1 day):** first QLoRA run (7B) on rented/owned GPU:
   `python training/train_qlora.py --dataset training/data/synth_train.jsonl`
   after setting `[finetune] enabled = true`; merge adapter → GGUF →
   `ollama create querymitra-sql`; point `[llm] model` at it (config only).
4. **Phase 4 (2–5 days):** eval + error analysis + one DPO round on hard
   negatives; iterate data where the model actually fails.
5. **Phase 5 (ongoing):** weekly retrain on accumulated approved queries;
   the model improves with usage. Realistic total to a trustworthy v1
   specialist: **~1–2 weeks part-time**; production-hardened: 3–6 weeks.

## Eval gates (must all pass before replacing the base model in config)
- Execution accuracy on `synth_val.jsonl` **and** the app golden set
  (`querymitra eval`) ≥ base Qwen2.5-Coder-7B, ideally +5 points.
- Held-out *unseen-schema* set (never in training): no regression vs base —
  this is the anti-overfit gate.
- Strict-JSON validity ≥ 99.5%; guardrail violations (writes, multi-
  statement) = 0; clarify precision on hard negatives ≥ 90%.
- Ocient habit check: ≥ 95% of time-filtered queries filter on the TimeKey;
  customer-scoped queries also filter the Clustering Key.
- Latency: p50 < 2 s/query served locally (GGUF Q4, laptop GPU/CPU).

## Risks / notes
- Synthetic-only training overfits templates — Phase 2 schema diversity and
  real feedback data are not optional.
- Licence: Qwen2.5-Coder is Apache-2.0; the fine-tuned adapter/GGUF can be
  shipped commercially. Keep training data licences equally clean.
- The specialised model complements, not replaces, the pipeline: schema
  linking, glossary, value grounding and guardrails stay — they are why a
  3B/7B specialist can beat a generic 14B on this job.

## Continuous training loop (implemented)
Decision: small model, trained continuously. One command runs the cycle:

```bash
make retrain        # or: querymitra retrain --db data/sample.db [--dry-run]
querymitra model-status     # registry: versions + current
querymitra model-rollback   # back to previous promoted version
```

Loop (`src/querymitra/services/retrain.py`, all thresholds in
`[training_loop]` config):
1. **Collect** — approved/feedback queries from the store + regenerated
   execution-verified synthetic data; real feedback up-weighted 3x.
2. **Dataset version** — merged, deduped, content-hashed
   (`data/model-versions/dataset-<hash>/train.jsonl` + manifest).
3. **Retrain** — QLoRA via `training/train_qlora.py` on the config base
   model (3B now; switching to 7B = edit `[finetune] base_model`, rerun).
   No GPU/deps = clean skip, nothing promoted.
4. **Eval gate** — candidate vs current execution accuracy (golden set +
   `synth_val.jsonl`); promote only if improvement >= `min_improvement`
   (default +0.01). A worse or equal model never replaces the current one.
5. **Registry + rollback** — every attempt recorded in
   `data/model-versions/registry.json` (keep last 5); rollback is one
   command and never deletes history.

Suggested cadence: retrain after every ~20 new approved queries
(`min_new_examples`) or weekly, whichever first; each 3B run is
0.5–2 h on a 12–16 GB GPU, so the loop is cheap enough to run often.
Serving stays config-only: point `[llm] model` at the promoted adapter/GGUF.
