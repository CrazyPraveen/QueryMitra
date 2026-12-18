# QueryMitra enhancement ideas — existing vs new AI layers

## Storage decision (where things live)
- **SQLite (metadata DB)** — catalog, profiling, glossary, examples, history,
  feedback, audit, model registry. Structured, queryable, zero-ops. Keep.
- **Vector DB (LanceDB embedded, Qdrant/pgvector at scale)** — embeddings of
  schema, glossary, values, examples, past questions. For semantic retrieval.
  Embedded first so deployment stays one process; swap by config.
- **Files (repo/config)** — config, prompts, training datasets (JSONL),
  eval golden sets, docs. Versioned in git. Keep.
- **Cache (in-memory -> Redis optional)** — semantic cache of question->result,
  metadata cache. Only when multi-user scale demands it.
Rule: structured truth in SQLite, similarity in vector DB, versioned artefacts
in files. Nothing important only in a file that the app must query at runtime.

## Existing AI features (v1.x)
Intent router; hybrid BM25+dense schema linking; value grounding; dynamic
few-shot; strict structured JSON output; guardrails + dialect-aware limits;
self-correction on execution error; auto-glossary; feedback -> few-shot;
synthetic data + QLoRA continuous retraining with eval gate; chart shaping.

## New AI layers — implemented in v1.1 (all config-gated under [ai])
- [x] 1. **Query decomposition / planner** — split complex questions into sub-questions
   (CTE plan), generate step by step, compose. Biggest accuracy win on hard SQL.
- [x] 2. **Critic / verifier agent** — second pass checks SQL against question +
   glossary + schema (wrong table? missing filter? fan-out join?) before execution.
- [x] 3. **Semantic metric layer** — named metrics (revenue, active_users) with one
   canonical definition; LLM must reuse, never reinvent. Consistency across answers.
- [x] 4. **Entity & value linking v2** — fuzzy/phonetic matching of user words to real
   distinct values, Tamil/ Tanglish terms -> glossary synonyms.
- [x] 5. **Result insight narrator** — after execution: 2-3 bullet insights, anomaly /
   trend callouts, "why" follow-up suggestions. Numbers only from result rows.
- [x] 6. **Chart recommender** — choose chart type from data shape + intent, not fixed rules.
- [x] 7. **Conversation memory** — follow-ups ("only Chennai", "compare with last month")
   resolved against prior SQL; user/team preferences remembered.
- [x] 8. **Active learning loop** — low-confidence answers queued for human label;
   labels become few-shot + training data automatically.
- [x] 9. **Schema drift watcher** — scheduled re-profile; alert + auto-update glossary/
   embeddings when tables/columns/values change.
- [x] 10. **Cost & performance optimiser** — EXPLAIN-aware rewriting, TimeKey/clustering
    enforcement for Ocient, result caching, small-model-first routing
    (3B default, escalate to 7B/14B only when confidence is low).
- [x] 11. **Privacy layer** — PII detection in results, masking by role, query audit
    explanations ("why was this blocked").
- [x] 12. **Multilingual + voice** — Tamil/Tanglish questions, spoken answers (TTS/STT
    open-source), same pipeline.
- [x] 13. **Multi-DB federation** — join across two connected DBs via DuckDB attach.
- [x] 14. **Eval expansion** — per-DB golden sets auto-grown from approved queries;
    regression dashboard per model version.

- [x] 15. **Tokenizer + context-window management** — token-budget manager
    (config context window, reserved output, per-section budgets), approx
    tokenizer fallback with optional tiktoken/transformers, priority
    truncation (examples drop first; question/system/metrics never), and
    per-request token usage reporting (`token_usage` in chat responses).

## Per-file enhancement map
- services/chat.py — planner, critic, memory, model routing/escalation
- services/retrieval.py — vector DB backend, entity linking v2, reranker tuning
- services/pipeline.py — drift watcher, incremental re-profile, metric layer seeding
- services/guardrails.py — EXPLAIN checks, privacy masking, cost limits
- services/store.py — metrics table, conversation memory, active-learning queue
- services/synthdata.py — harder synthetic families from real failures
- api/server.py + static/index.html — insights, follow-up chips, voice, i18n
- training/ — hard-example mining from critic rejections, DPO from edits
