# OcientAI build plan

Repo: CrazyPraveen/ocientai (private). Local workspace: ~/workspace/sql-chatbot
Rules: config-only model/provider/DB changes; strict structured output; no hardcoding;
tests with every module; push per completed module or at least hourly checkpoint;
hourly runs stay silent in chat unless blocked/complete; daily summary 19:00 IST;
protect the user's free weekly token limit (one module per run, no media generation).

## Modules (in order)
1. [x] Skeleton: config, domain models, LLM port, mock provider, guardrail tests
2. [x] Project foundation: pyproject, README, LICENSE, .gitignore, CI, Makefile, Docker
3. [x] Metadata store (SQLite): connections, schemas, tables, columns, keys, indexes
4. [x] DB adapter port + SQLite/DuckDB adapter + sample Ocient-like dataset
5. [x] Run Metadata pipeline (incremental, progress, logs)
6. [x] Run Profiling: distinct counts/values (capped), null %, min/max, samples, PII tags, join inference
7. [x] Run Glossary: auto terms/synonyms/metrics, editable, versioned
8. [x] Embeddings + hybrid retrieval (BM25 + dense) + schema linking + value grounding
9. [x] LLM adapters: Ollama, vLLM/OpenAI-compatible, structured JSON, retries
10. [x] Chat engine: intent router, dynamic few-shot, SQL generation, validation (sqlglot), self-correction
11. [x] Execution layer: read-only guardrails, LIMIT/timeout, Ocient TimeKey/Clustering warnings
12. [x] Ocient adapter: pyocient/JDBC, information_schema + sys catalog, semantic models, MCP option
13. [x] More adapters: Postgres, MySQL (config-selected)
14. [x] API (FastAPI): connections, run metadata/profiling/glossary/all, chat, feedback, history
15. [x] Frontend: connect DB, Run buttons with progress, chat, SQL/answer/table/chart rendering (ECharts)
16. [x] Feedback learning: approved queries -> few-shot store; thumbs up/down -> preference dataset
17. [x] Eval harness: golden questions, execution accuracy, latency, model comparison report
18. [x] Fine-tuning kit: QLoRA SFT dataset export + training scripts (optional, config-gated)
19. [x] Hardening: auth, secrets handling, audit log, rate limits, docs, release v1.0

## Definition of done
Connect a DB -> Run All -> ask questions -> correct SQL/answer/chart by intent,
verified by tests + eval harness, documented, pushed to GitHub.

## Progress notes
- 2026-12-19: Modules 2-17 implemented and tested locally (stdlib-first core;
  FastAPI/Postgres/MySQL/Ocient drivers are optional extras). Ocient/Postgres/MySQL
  adapters use information_schema (+ Ocient sys catalog extras) but are not yet
  live-tested — needs a real connection. Module 18: SFT export done, training
  scripts pending. Module 19: guardrails/audit basics done; auth/rate-limits pending.
- GitHub: repo created/selected by Praveen; code pushed there (rename to OcientAI pending in repo Settings).
  .github/workflows/* cannot be pushed (403, no workflows permission) — local only.
- 2026-12-19 (later): modules 18-19 completed — QLoRA kit (SFT/DPO export +
  training script), auth/rate-limit/audit hardening, embeddings hybrid retrieval,
  generic-adapter PK/FK + full profiling, bar/line/pie frontend, 11-question
  eval at 1.0 execution accuracy (mock). Released as v1.0.0. Remaining known
  limits: live Ocient/Postgres/MySQL verification needs real connections.
