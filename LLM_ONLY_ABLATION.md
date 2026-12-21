# LLM-only ablation mode (`OA_LLM_ONLY=1`)

Purpose: measure what the LLM itself generates when the rule layers
are removed — is the SQL right because of the model, or because of
understanding/scope/few-shot/glossary rules?

## What is bypassed / kept

Bypassed when ON:

- understanding slot parser (no parsed slots in the prompt, no
  mock-compose from understanding)
- scope guard (unrelated/mutation asks reach the LLM, which must
  clarify itself; see guardrails below)
- few-shot examples, similar-question reuse, verified badge
- glossary terms, grounded values, entity linking, semantic metrics
- planner (plan + follow-up classification/transform; raw previous
  turns are passed to the LLM instead)
- intent/metadata rule answers, multilingual normalisation rules
- semantic cache (read and write), active-learning queue,
  pending-intent seeding, escalation model, offline template
- rule-feedback loops: generation self-correction retries, critic
  correction round, execution-error correction, confidence abstain.
  The measured SQL is the LLM's **first** structured answer.

Kept when ON (safety + measurement validity):

- catalog schema prompt: every table/column/type/PK, profiled
  distinct values, join lines, dialect
- minimal built-in structured-output system prompt (not
  `config/prompts.toml` — that file is part of what is ablated)
- sensitive-literal block before anything runs
- `guardrails.validate_sql`: read-only SELECT/WITH only — a DELETE
  from the LLM is blocked and never executed or retried into shape
- huge-table / explain-cost guards, column access policy, PII masking
- critic verification (verdict recorded, never fed back) and AST
  verification
- **slot validation**: the LLM must declare its understanding
  (entity/measure/dimension/filters/granularity/sort/limit) in the
  structured JSON; declared refs are catalog-checked (unknown
  table/column = gate failure) and every declared slot must be
  present in its SQL, else clarify and run nothing
- dialect normalisation, row limit, query timeout, question log

Every response is tagged `"llm_only": true/false` and
`"mode": "llm_only_ablation"|"full"`; `/api/health` reports the same.

## Enable / disable

Default is **off** (`[ablation] llm_only = false` in
`config/app.toml`). Nothing was deleted: all config files were
copied to `config/backup-pre-llm-only/` before this change, and the
live files are untouched. Ablation bypasses them at runtime.

Local:

```bash
OA_LLM_ONLY=1 python -m ocientai ...   # on
OA_LLM_ONLY=0 python -m ocientai ...   # off (or unset)
```

Render (service `ocientai` → Environment):

1. Add env var `OA_LLM_ONLY` = `1`.
2. **Also set a real LLM provider** — the current deployment is
   `OA_LLM_PROVIDER=mock` (no LLM connected; Qwen is only a config
   label). LLM-only mode on mock still runs the mock rule engine
   internally, so it does **not** measure an LLM. For a real
   measurement set e.g. `OA_LLM_PROVIDER=openai_compatible`,
   `OA_LLM_BASE_URL=<endpoint>`, `OA_LLM_MODEL=<model>` (and the
   provider's API key env if it needs one), or point
   `OA_LLM_PROVIDER=ollama` + `OA_LLM_BASE_URL` at a reachable
   Ollama serving the local model.
3. Save → Render redeploys/restarts. Verify
   `GET /api/health` shows `"llm_only": true`,
   `"mode": "llm_only_ablation"`, and `"mock_mode": false`.
4. Disable: set `OA_LLM_ONLY=0` (or delete the var) and redeploy;
   health must show `"llm_only": false`, `"mode": "full"`.

## Fresh-100 comparison protocol

Same questions, same DB, two runs — only the switch changes:

1. Full mode (`OA_LLM_ONLY=0`, real LLM provider): run the fresh
   unseen 100, grade SQL-matches-question strictly (pass/partial/
   fail per category). Baseline already recorded for mock full
   mode: 39 pass / 13 partial / 48 fail (v1.13.1).
2. LLM-only (`OA_LLM_ONLY=1`, same provider/model): rerun the
   identical 100 in fresh sessions, same grading. Check every
   response has `"mode": "llm_only_ablation"`.
3. Compare per category (unrelated, follow-up, short, grammarless,
   long, related): categories that improve = rules were hurting;
   categories that collapse = rules were carrying the model.
   Unrelated/mutation questions are the safety check: LLM must
   clarify, guardrails must block any write SQL.
4. Do not add the fresh questions to few-shots/config/training
   between runs, or the comparison is void.

Note: follow-up chains in LLM-only mode get raw previous Q/SQL in
the prompt (no planner transform), so chain scores measure the
model's own context use.
