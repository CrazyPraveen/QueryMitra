# OcientAI

> `OA_*` env vars are primary (legacy prefix still honoured as fallback).

Free, open-source, lightweight SQL chatbot. Connect any database (Ocient first),
click **Run All**, then ask questions in plain language and get the right output —
SQL only, a plain-text answer, a table, or a chart — based on intent.

Everything is config-driven: change the LLM model/provider or database adapter in
`config/app.toml` (or via `OA_*` environment variables). No hardcoding, strict
structured output, ports-and-adapters architecture, stdlib-first core.

## Quick start (no dependencies, no GPU)

```bash
make demo          # creates a sample Ocient-like DB, runs metadata+profiling+glossary, asks a question
make test          # run the test suite (zero installs)
make selftest      # suite + demo + eval, clear pass/fail summary (see TESTING.md)
make eval          # golden-question eval (execution accuracy)
make serve         # web UI + API on http://localhost:8765
ocientai preflight # first-connect doctor: connection/schema/keys/history/few-shot checks (see FIRST_CONNECT.md)
```

Or manually:

```bash
PYTHONPATH=src python3 -m ocientai.cli init-sample --db data/sample.db
PYTHONPATH=src OA_LLM_PROVIDER=mock python3 -m ocientai.cli run-all --db data/sample.db
PYTHONPATH=src OA_LLM_PROVIDER=mock python3 -m ocientai.cli ask --db data/sample.db "how many customers are there?"
```

## Use a real open-source LLM

Install [Ollama](https://ollama.com), pull a model, point config at it:

```bash
ollama pull qwen2.5-coder:14b     # sweet spot; :7b for laptops, :32b for big GPUs
# config/app.toml already defaults to ollama + qwen2.5-coder:14b
```

Any OpenAI-compatible endpoint (vLLM, llama.cpp server, LM Studio) works too:
set `provider = "openai_compatible"` and `base_url` in `config/app.toml`.

## How it works

1. **Run Metadata** — schemas/tables/columns/keys/indexes (Ocient: + TimeKey,
   Clustering Key, semantic models).
2. **Run Profiling** — distinct counts + capped distinct values, null %, min/max,
   samples, PII tags, inferred joins.
3. **Run Glossary** — auto business terms, synonyms, metrics; human-editable.
   Run All / Run Glossary also seed **verified few-shot examples per table**
   (`examples_per_table`, default 3: count, aggregate-by-dimension, top-N —
   execution-checked before storing, tagged by table). Per question, retrieval
   still picks the dynamic top `top_k_examples` (default 5) from the whole pool.
4. **Chat** — intent router → hybrid retrieval (BM25 + optional embeddings) →
   schema linking + value grounding → dynamic few-shot → strict-JSON SQL
   generation → validation/guardrails → execution → self-correction on error →
   SQL / answer / table / chart by intent.
5. **Feedback** — approved queries become few-shot examples; ratings become a
   preference dataset for later QLoRA fine-tuning.

## Connect a real database

Adapters are config/env-selected; credentials come from the environment only,
never from code or config files:

```bash
pip install "ocientai[ocient]"     # or [postgres]/[mysql]/[db2]/[sqlserver]/[mongodb]
export OA_DB_ADAPTER=ocient          # ocient|postgres|mysql|db2|sqlserver|mongodb|sqlite
export OA_DB_DSN="<driver connection string>"
export OA_DB_NAME="<database name>"
PYTHONPATH=src python3 -m ocientai.cli run-all
PYTHONPATH=src python3 -m ocientai.cli serve
```

Metadata/profiling/glossary then run against that database. Ocient extras
(TimeKey / Clustering Key from the sys catalog) are read best-effort, and
generated SQL is warned when a big-table query skips its TimeKey filter.
Use a **read-only** database user — OcientAI also enforces read-only SQL,
row limits and timeouts itself.

### Supported databases

Structure varies per database, so each adapter reads that system's own
catalog and speaks its dialect; everything downstream (profiling, glossary,
retrieval, chat) works on one common catalog model. Switching database is
config/env only (`OA_DB_ADAPTER` + `OA_DB_DSN`).

| Adapter | Driver (extra) | Metadata source | Dialect handling |
|---|---|---|---|
| `ocient` | pyocient (`[ocient]`) | information_schema + sys catalog | ANSI SQL, TimeKey/Clustering warnings |
| `postgres` | psycopg (`[postgres]`) | information_schema | `LIMIT`, statement timeout |
| `mysql` | PyMySQL (`[mysql]`) | information_schema | backtick quoting, `LIMIT` |
| `db2` | ibm_db (`[db2]`) | SYSCAT catalog (columns/keys/indexes) | `FETCH FIRST n ROWS ONLY` |
| `sqlserver` | pyodbc (`[sqlserver]`) | information_schema + sys.indexes | `[bracket]` quoting, `SELECT TOP n` |
| `mongodb` | pymongo (`[mongodb]`) | schema inferred by sampling documents (nested fields, types) | SQL subset translated to aggregation pipelines; read-only stage allow-list |
| `sqlite` / `duckdb` | stdlib / duckdb (`[duckdb]`) | PRAGMA / information_schema | `LIMIT` |

MongoDB has no fixed schema: Run Metadata samples documents per collection
and infers fields (including nested `address.city` paths), types and
nullability; profiling/glossary then work as usual, and generated SQL
(SELECT/WHERE/GROUP BY/ORDER BY/LIMIT, COUNT/SUM/AVG/MIN/MAX) is translated
to an aggregation pipeline. Raw JSON pipelines are accepted as
`collection:[{...}]` if every stage is read-only (`$out`/`$merge` rejected).

Adapters other than SQLite are unit-tested with fakes; live-test against a
real read-only connection before production use.

## Security

- Set `OA_API_KEY` (or `[security] api_key`) to require `X-API-Key` /
  `Authorization: Bearer` on every `/api/*` route except `/api/health`.
  Empty key = open, local development only.
- `[security] rate_limit_per_minute` caps requests per client IP (429s).
- `[security] audit_log` records every API action (`GET /api/audit`).
- Profiling never stores PII values unless you explicitly enable it.

## Embeddings (optional hybrid retrieval)

BM25 works offline by default. For dense retrieval + reranking, pull an
embedding model and flip one config flag:

```bash
ollama pull bge-small-en-v1.5   # or any embedding model you configure
# config/app.toml: [embeddings] enabled = true
```

If the embedding endpoint is down, retrieval falls back to BM25 automatically.

## Fine-tuning (optional QLoRA)

Approved queries and thumbs up/down become training data:

```bash
ocientai export-sft && ocientai export-dpo
python training/train_qlora.py --check
```

See `training/README.md`. Fine-tune only after real usage, and keep the base
model until the adapter beats it on `make eval`.

## AI enhancement layers (v1.1)
All config-gated under `[ai]` in `config/app.toml`: query planner, critic/
verifier, semantic metrics, fuzzy + Tamil/Tanglish entity linking, insight
narrator, chart recommender, conversation memory, active learning, schema
drift watcher, small-model-first routing/escalation, semantic cache, PII
masking by role, voice hooks (STT/TTS), multi-DB federation (DuckDB/SQLite
attach), vector store (embedded/LanceDB), eval auto-growth + regression
report. See `ENHANCEMENTS.md`. Storage: SQLite = structured truth, vector
store = similarity, git files = versioned artefacts.

## Mine completed-query history as few-shot

Real queries people already ran are the best few-shot examples. OcientAI
mines them (config `[history_mining]`, on by default): Ocient reads
`sys.completed_queries` + `sys.completed_queries_persistent` (sql is stored
lowercase; visibility depends on your role — own queries, or all with
VIEW QUERIES), Postgres uses `pg_stat_statements` when installed. Successful
SELECTs are filtered (system/internal/failed removed), literals parameterised
for privacy, deduped by structure, ranked by frequency/recency, given a
reverse-generated question (LLM or template), and queued for human approval —
approved pairs become few-shot + training data tagged `source=history`.

```bash
ocientai mine-history        # fetch + queue candidates
ocientai history-queue       # review pending candidates
ocientai history-approve 3   # approve -> few-shot example
ocientai history-reject 4
# API: POST /api/history/mine · GET /api/history/candidates
#      POST /api/history/candidates/{id}/approve|reject
```

## Granular refresh (table / column / values)

No need to re-run everything when one thing changes:

```bash
ocientai refresh table orders            # metadata+profiling+glossary+examples, one table
ocientai refresh column orders status    # one column's distinct/null/min/max/values
ocientai refresh values orders channel   # values only (distinct/sample/min/max)
ocientai refresh values orders           # values for every column of one table
# API: POST /api/refresh/table/{t} | /api/refresh/column/{t}/{c} | /api/refresh/values/{t}[/{c}]
```

Other tables/columns are untouched (tested). The schema drift watcher uses
column/table-level refresh automatically and only falls back to a full
Run All when tables/columns were removed.

## API

`GET /api/health` · `POST /api/run/{metadata|profiling|glossary|all}` ·
`POST /api/chat {question}` · `GET /api/catalog` · `GET/PUT /api/glossary` ·
`POST /api/feedback` · `GET /api/history` · `GET /api/audit` ·
`POST /api/refresh/{table|column|values}/{table}[/{column}]` · `POST /api/drift`

Stdlib HTTP server by default; `pip install ocientai[api]` for FastAPI.

## Future layers (v1.2, [future] config)
Provenance on every answer, calibrated confidence with abstention, AST-style
SQL verification, labelled forecasts, proactive anomaly alerts
(`ocientai watch-anomalies`, `/api/alerts`), optional differential privacy,
prompt-injection/feedback-poisoning defence, per-query cost/carbon estimates,
offline template mode, canary rollout (`canary_percent`, rollback = 0),
fairness warnings, Tamil/accessible UI, and an MCP stdio server
(`ocientai mcp`) exposing ask/run_metadata/glossary/metrics tools.
See FUTURE.md for what is done vs truly future.

## License

Apache-2.0. See `LICENSE`.

## Scope guard, question log, huge tables

Irrelevant questions (greetings, weather, news, general knowledge, unrelated
coding) are classified **before** any LLM or database work and get a polite
redirect listing your actual tables/metrics — no query is run (`[scope]` in
config). Every question is logged with scope/intent/SQL/outcome/latency/
feedback; similar past questions are reused as few-shot and
`/api/question-analytics` shows unanswered/out-of-scope patterns. Answers
execute live at ask time; the semantic cache is TTL-bound and invalidated by
any refresh/drift. Huge tables (100M+ rows) are profiled from a bounded
sample with approximate distinct counts labelled as such, distinct values are
stored only under a cap, and queries are blocked for `SELECT *` or missing
TimeKey/clustering/index filters, with an EXPLAIN cost gate (`[guards]`).

See `IMPROVEMENTS.md` for the v1.4 speed/scale/automation audit (done vs deferred), `make bench` for latency/profiling numbers, and `[performance]`/`[automation]` in `config/app.toml`.

## Remote MCP + agents (v1.15.0)

Remote MCP: `POST /mcp` JSON-RPC (`initialize`, `ping`, `tools/list`,
`tools/call`, notifications) with the same tools as stdio (`ask`,
`agent_ask`, `glossary`, `metrics`, `catalog`, `anomaly_check`;
`run_all`/`run_metadata` only when `[mcp] allow_heavy_tools=true`).
Fail-closed: remote MCP returns 503 until `OA_API_KEY` is set in the
environment (never commit a key), unless `[mcp] allow_insecure=true`
for local dev only. Send `Authorization: Bearer <key>` (or
`X-API-Key`), plus `X-Tenant-Id`/`X-Tenant-Key` for a tenant. Every
call is tenant-isolated, rate-limited per tenant+IP, row/byte capped
(`[mcp] max_rows`/`max_result_bytes`) and audit-logged (question
stored as a hash by default).

```bash
curl -s https://ocientai.onrender.com/mcp \
  -H "Authorization: Bearer $OA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

MCP client config (remote HTTP server):

```json
{"mcpServers": {"ocientai": {
  "url": "https://ocientai.onrender.com/mcp",
  "headers": {"Authorization": "Bearer ${OA_API_KEY}"}}}}
```

Agent layer: `POST /api/agent/ask {question}` (same auth) runs
planner -> SQL -> validator -> insight with `[agents]` step/time/
token budgets; low confidence clarifies instead of answering
confidently wrong. Proactive `DigestAgent`/`AnomalyAgent` run on the
existing scheduler when `[agents] digest_schedule`/
`anomaly_schedule` are set, notifying via the existing webhook.
