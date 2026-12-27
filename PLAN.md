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

## Pending competitor-inspired improvements (20 Dec 2026)
Done in v1.10.0 (code, not deployed):
1. [x] Verified-query exact match + badge
2. [x] Semantic model export/import + diff (JSON, git-friendly)
3. [x] Benchmark/eval dashboard UI + active-learning panel/API
4. [x] Row/column security policies per role (config)
5. [x] Scheduled answers (webhook; email/Slack via webhook destination)
6. [x] Embeddable chat widget + API v1/OpenAPI
7. [x] Document search alongside DB (BM25)
8. [x] Python follow-on sandbox (safe AST, config-gated, default off)
Plus glossary/metadata/profiling/retrieval/calibration/chart/narrator/
history/cache/scheduler improvements (services/improvements.py).

Base code/structure:
- [x] Full domain rerun v1.9.0: 8,065/8,065 (stable crc32 seed); retest after v1.10
- [ ] Deploy v1.10 live verify (Render manual deploy; not done in this task)
- [x] Training data regenerated multi-domain (7 schemas incl. housing)
- [x] Per-tenant source DB routing; SSO OIDC/JWT scaffolding (fail-closed)
- [ ] Real local LLM eval vs mock — BLOCKED: Praveen laptop Qwen setup
- [ ] Load orders+order_items TiDB — BLOCKED: TiDB password reset/rotation first
- [ ] Manual Run All — Praveen; repo rename — Praveen (GitHub Settings)
- [ ] First GPU training run — BLOCKED: GPU/rental/Colab decision
- [x] DEPLOY.md HF paid correction (Render-first free)

## Remote MCP + agents (approved 27 Dec 2026, built v1.15.0)
Memory fix v1.14.4 pushed/deployed/verified live first, then built.

### Remote MCP server — [x] done v1.15.0 (POST /mcp, fail-closed auth, tenant isolation, caps, audit; Ocient sys.mcp_tools client still future)
- Stdio MCP already exists (`ocientai mcp`, tools: ask,
  run_metadata, run_all, glossary, metrics, catalog,
  anomaly_check). Next: remote MCP over HTTP (streamable HTTP/SSE)
  so Claude/Cursor/VS Code, Slack/WhatsApp bots and customer
  agents can call OcientAI as their data tool without raw DB access.
- Requirements: auth (API key/OAuth, fail-closed), per-tenant
  isolation (tenant-scoped store/catalog/cache, no cross-tenant
  leak), read-only SQL guardrails unchanged, audit log per tool
  call, row + byte caps on every tool result (reuse v1.14.4
  budgets), heavy-op budget for run_all/run_metadata, rate limits.
- Also consume Ocient's own `sys.mcp_tools` as an MCP client where
  available (adapter option, config-gated).

### Agent layer — [x] done v1.15.0 (planner/SQL/validator/insight, digest/anomaly agents, /api/agent/ask + MCP agent_ask)
- Planner -> SQL agent -> validator/critic -> insight agent on top
  of the existing engine (slot gate + guardrails stay authoritative;
  agents never bypass validation or clarify-instead-of-wrong-SQL).
- Proactive agents on the existing scheduler/watcher: daily digest
  agent, anomaly investigator (metric deviation -> drill-down
  questions -> summary), follow-up investigator for deep chains.
- Every agent action: tenant-scoped, audited, byte/row capped,
  cost-accounted, config-gated; prove on fresh unseen wording,
  never add held-out/fresh questions to few-shots.
