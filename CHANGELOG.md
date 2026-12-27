# Changelog

## v1.15.0 — remote MCP + agent layer (27 Dec 2026)
- Remote MCP over HTTP: `POST /mcp` JSON-RPC sharing one dispatch
  with stdio (stdio unchanged); tools ask/agent_ask/glossary/metrics/
  catalog/anomaly_check, run_all/run_metadata gated by
  `[mcp] allow_heavy_tools` + heavy-op budget. Fail-closed: 503
  until `OA_API_KEY` is set (allow_insecure local-dev opt-in only);
  tenant isolation via X-Tenant-Id/Key, per-tenant+IP rate limit,
  row/byte caps, audit entry per call (question hashed by default).
- Agent layer (`services/agents.py`): Planner/SQL/Validator/Insight
  orchestrator with config step/time/token budgets, clarify instead
  of confident-wrong; Digest/Anomaly proactive agents on the
  existing scheduler + webhook. Exposed as `POST /api/agent/ask`
  and MCP tool `agent_ask`. Mock mode deterministic.
- Config `[mcp]`/`[agents]` in app.toml (+ tuning mirror), README/
  API docs with curl + MCP client config. No held-out/fresh
  questions in few-shots; v1.14.4 memory bounds reused, not regressed.

## v1.14.4 — memory bounds for small instances (27 Dec 2026)
- Trigger: Render free (512MB) OOM restart 27 Dec 9:29 AM IST after
  a burst of new/probe tenants, each creating a view
  (engine+store+pool) and running the startup pipeline; startup
  baseline is only ~31MB, so unbounded growth/spikes were the class.
- Tenant views are now LRU + TTL bounded (`max_tenant_views`,
  `tenant_view_ttl_seconds`); eviction closes pools and stores.
  Startup pipelines run on a bounded shared executor, deduped per
  tenant, under one heavy-operation budget
  (`max_heavy_operations`) shared with Run All/metadata/profiling/
  glossary and export.
- `apply_limit` clamps an existing huge LIMIT/TOP/FETCH (incl.
  `LIMIT off,n`, `LIMIT ALL`) down to the cap in every dialect;
  smaller caps and string literals untouched. Execution collects
  rows under row + byte budgets (`result_byte_limit`) via
  fetchmany/streaming cursors (pymysql SSCursor / unbuffered,
  Postgres named cursor where available); export streams
  cursor -> exporter -> socket under `export_byte_limit`, no
  materialised copy.
- Small-instance `[performance]` defaults: 16 HTTP threads, 1MB
  request bodies, 4 concurrent chats, pool 2, profile workers 2,
  export 20k rows. Rate-limiter buckets TTL-pruned + count-capped;
  LLM/embedding responses read under
  `provider_response_max_bytes`; semantic cache (memory + SQLite)
  is byte/entry/row budgeted. `MALLOC_ARENA_MAX=2` in Docker image.
- Behaviour otherwise unchanged; LLM-only mode intact; no
  held-out/fresh questions added to few-shots.

## v1.14.3 — slot gate: LLM-declared multi/derived/expression slots (21 Dec 2026)
- Comma multi-refs and expression measures split/validated per ref;
  derived SELECT/CTE aliases accepted only when defined in SQL;
  expression grouping (date/CASE alias) satisfies base column;
  grouping by a single filtered value is redundant.
- Declared sort advisory unless ranking/top-N asked; metadata/explain
  answered from catalog without requiring SQL; short follow-ups
  inherit prior grouping/filters for validation and SELECT * cannot
  replace a grouped/ranked prior query. No few-shot additions.

## v1.14.2 — slot gate: qualified refs + COUNT(*) declared slots (21 Dec 2026)
- LLM-declared understanding normalises schema-qualified refs
  (`test.customers`, `` `test`.`customers` ``, `customers.city`) to
  catalog tables/columns instead of dropping them as unknown; a bare
  dimension column (`city`) resolves against the declared/entity
  table (or unique catalog owner) with its table inferred.
- `measure_column="*"` (or `"1"`/`customers.*`) is the COUNT(*)
  row-count slot when operation is count; `SUM(*)` stays invalid.
- Slot gate / critic treat qualified FROM/JOIN in SQL
  (`FROM test.customers`) as the catalog table; unknown qualified
  tables, ghost columns and dropped GROUP BY still fail the gate.

## v1.14.1 — Groq/OpenAI-compatible 403 fix (21 Dec 2026)
- Base URL normalisation: `.../openai/v1`, `.../openai`, trailing
  slash, or a pasted full `/v1/chat/completions` endpoint all resolve
  to one `/v1/chat/completions` (no doubled `/v1/v1`).
- Requests now send `User-Agent: OcientAI/1.0` instead of the default
  `Python-urllib` agent some provider CDNs/WAFs reject with 403, and
  the API key/model are stripped of paste whitespace/quotes.
- Provider HTTP errors surface status + error message/code (body
  capped, credential-redacted) instead of bare `HTTP Error 403`, so
  bad key vs WAF block vs model-access is diagnosable from the UI/log.
- `OA_LLM_API_KEY` declared in the Render blueprint (sync: false).

## v1.14.0 — LLM-only ablation mode + fresh-100 scope/metadata/dialect fixes (21 Dec 2026)
- `OA_LLM_ONLY=1` (or `[ablation] llm_only = true`, default off):
  safe ablation bypassing understanding/scope/few-shot/glossary/
  planner/cache/metadata rules and rule-feedback correction loops;
  LLM gets catalog schema + minimal structured prompt only.
  Guardrails (read-only SELECT/WITH, huge-table/access, sensitive
  literals), critic/AST verification and slot validation against
  the LLM's declared understanding stay on. Responses/health are
  tagged `llm_only`/`mode`; mock provider is explicitly warned as
  not measuring an LLM. Config files copied (not deleted) to
  `config/backup-pre-llm-only/`; see `LLM_ONLY_ABLATION.md`.
- Fresh-100 classes (general, no few-shot additions): mutation and
  personal-advice scope guards run before the analytic parser;
  metadata questions answer named-table columns / bare schema from
  the catalog; sql-only phrasing ("only the SQL, do not run it")
  honoured; MySQL dialect normalisation for SQLite-spelled
  substr/CAST/strftime template SQL.
- Held-out and fresh-unseen questions still NOT added to few-shots.

## v1.13.1 — remaining v1.13 decision/chip classes (21 Dec 2026)
- Short entity+granularity questions are new in any word order,
  grounded by catalog table/row/measure tokens and glossary
  synonyms (monthly taxi trips, orders weekly, revenue monthly);
  unknown or dimension-only nouns still clarify.
- Clarified/failed intended questions persist as pending intent;
  a granularity (or other short transform) switch rebuilds that
  intended question instead of slot-gating against the stale
  answered anchor. Reset clears pending intent.
- Repeating an applied follow-up/chip exactly is idempotent
  (same SQL/result), including values absent from the profiled
  distinct sample; applied segments never stack.
- Held-out and fresh-unseen questions still NOT added to few-shots.

## v1.13.0 — v1.12 live rerun fix loop (21 Dec 2026)
- Bare metadata (tables/show tables/schema) always a new metadata
  question, never a follow-up; reset/start over clears context;
  bare table noun and granularity+entity are new questions, weekly
  instead rebuilds from the monthly anchor.
- Wrapped ranked SQL: remove-filter, break-down regroup and bare
  value replace operate on the inner query and re-wrap, so deep
  chains keep/drop exactly the named slot; same-column value
  replaces, never IN-accumulates. Applied chips not re-offered.
- Top-N dimension never groups by identity/id columns; window
  peak-per-group MySQL alias/group execution fixed; no pie chart
  on single-row percentage; redundant HAVING removed.
- Server HTTP framing fixed for urllib chunked/IncompleteRead.
- Held-out 100 questions still NOT added to few-shots.

## v1.12.0 — v1.11 live failures + conversation memory (21 Dec 2026)
- Slot gate recognises analytic measure shapes (median window, ratio,
  ratio-percent, conditional average, percent-of-condition, list-rows
  order/limit) and MySQL day/hour buckets instead of demanding literal
  aggregate functions — correct SQL no longer clarifies.
- Confident-wrong fixes: primary-key row noun ("by trips") never groups,
  origin/destination route pairs filter both ends, glossary no longer
  invents SUM metrics for type/status/code columns, mock parses
  schema-qualified tables, execution-correction failure clarifies
  instead of HTTP 500.
- Conversation memory: last 10 turns with structured state (slots,
  rows, chart, offered follow-ups); explicit follow-up (inherit slots,
  change only the named one) vs new question (reset) vs ambiguous
  (clarify) decision for one-word, suggestion-chip, sentence and
  compound follow-ups; grounded why-explanation from stored rows;
  decision + context in the LLM prompt and system prompt, same
  decision deterministically in mock mode.
- Charts: y is always a measure, extra label column becomes series,
  all measures kept as series; empty single value stated plainly;
  sort-after-top-N re-sorts display without changing selection.
- Held-out 100 questions still NOT added to few-shots.

## v1.11.0 — live 100-question review fix (20 Dec 2026)
- Server: HTTP/1.1 keep-alive framing, complete JSON errors, bounded
  threads/payloads; startup auto metadata+profiling+glossary with honest
  readiness gate (profiled catalog + examples required).
- Slot-validation gate: group/filter/join/measure/limit/sort must be in
  SQL else clarify — never confident-wrong. 100 review questions NOT
  added to few-shots (held-out).
- Entity linking morphology, fare-vs-total exact measure, big composer
  (multi-measure/ratio/window/moving/growth/buckets/median/weekday),
  follow-up transforms, grammar/short, empty/join semantics.
- Local held-out 102/102, unseen variants 70/70, domains 8065/8065,
  selftest 82/82.

## v1.10.0 — improve-all + pending (20 Dec 2026)
- Glossary synonym proposals/approval, conflicts, version snapshots/diff;
  metadata lineage, freshness, semantic types, join confidence; profiling
  quality/histogram/PII/incremental plan; schema-linking recall; few-shot
  MMR diversity + expiry; intent calibration; chart types + SVG export;
  narrator provenance; active-learning + benchmark UI/API; history-mining
  threshold suggestion; cache tuning; scheduler retry/backoff/history.
- Competitor items: verified-query badge, semantic export/import/diff,
  benchmark UI, row/column security policies, scheduled answers,
  embed widget, document search, safe config-gated Python sandbox.
- API versioning (/api/v1 alias) + OpenAPI; per-tenant source DB routing
  (DSN via env-var name only); SSO OIDC/JWT scaffolding, fail-closed.
- Multi-domain training regen (7 schemas incl. housing, execution-filtered;
  generator in training/gen_multi_domain.py, JSONL reproducible).
- DEPLOY.md: Hugging Face Docker/Gradio requires paid PRO; Render-first free.
- eval/run_domains.py stable crc32 seed.

## v1.9.0 — full generalization audit (every file)
- Audited all 229 files (GENERALIZATION_AUDIT.md, file-by-file
  classification). Runtime src+config+UI derive entity/measure/
  filter/join from the connected catalog; business-noun examples
  stripped from config banks (prompts/intent/chart/understanding/
  synonyms/seeds now catalog-placeholder templates), metric/glossary
  seeds catalog-derived with catalog-gated named metrics, synthdata
  families catalog-parameterised, mock complex shapes composed from
  join graph, suggestions/golden/bench catalog-generated.
- Unseen-domain proof eval/run_domains.py: hospital, sales,
  auctions, network, military schemas, catalog combinatorial cases
  scored row-for-row vs gold SQL (see audit/report for pass rates).
- General fixes from domain failures: explicit measure phrases
  ending in count/rate/level, top-N dimension values in multiword
  tables, "show me total <table>" counts, X-by-Y table grouping
  (catalog words beat stop words), numeric type trusted over name
  hints, singular bases->base.


## v1.8.9 — general slot defaults + catalog combinatorial eval
- Slot defaults in understanding/composer, derived from the catalog
  (no sample names): compound table/column spellings
  (orderitems = order_items), "X by Y" groups X by table Y through
  the join graph with count default, entity+id ("customer 8 ...")
  is a primary-key filter (other mentioned table is the entity),
  bare nouns ("tables", bare table name) list/count instead of
  clarifying, empty tables answer 0. Min/max operation now chosen;
  club-word matching is word-boundary ("emergency" != "merge");
  plural "per customers" groups, singular "per customer" is ratio.
- Catalog-generated combinatorial eval
  (eval/gen_catalog_combinatorial.py +
  eval/run_catalog_combinatorial.py): from any catalog, table x
  dimension x filter x measure x wording variants with gold SQL.
  4,231/4,231 pass (sample 2,325 + hospital/education 1,906);
  deterministic sample wired into selftest
  (tests/unit/test_catalog_combinatorial.py), including an empty
  table on the new schema.

## v1.8.8 — MySQL foreign-key catalog query fix
- MySQL/TiDB has no `information_schema.constraint_column_usage`
  view, so the ANSI FK join failed during Run Metadata. MySQL now
  reads `referenced_table_name`/`referenced_column_name` directly
  from `information_schema.key_column_usage`
  (`referenced_table_name IS NOT NULL`, scoped to the connected
  database).
- PK/FK constraint joins also match on table name (and schema), so
  same-named constraints in other tables/schemas cannot cross-mark
  columns.
- Regression test covers MySQL fetch_catalog FK joins + database
  scoping.

## v1.8.7 — MySQL derived-table alias fix (error 1248)
- Stratified profiling sample now aliases inner newest/oldest derived
  tables (`oa_newest`/`oa_oldest`) as well as outer `oa_sample`;
  MySQL/TiDB rejected unaliased branches during Run Profiling on
  large partitioned tables.
- Audit: same alias added to SQLite stratified sample and generated
  distinct-value / repeat-customer derived tables.
- Regression test covers MySQL profile_table with partition_column.

## v1.8.6 — connection pool recursion fix (generic/MySQL adapters)
- Root cause of "connection pool exhausted" on TiDB Run Metadata:
  `pooled_adapter` used `adapter._connect` as the pool factory while
  setting `_connect_override = pool.acquire`, and `_connect()`
  delegates to the override — so acquire recursed
  (acquire -> factory -> _connect -> acquire) until all pool slots
  were "created", then timed out. Factory now bypasses the pool
  (raw override if set, else bound `_connect`) and `_connect` itself
  is replaced with `pool.acquire`, like the SQLite branch.
- Mongo adapter (has `_connect_override`, no `_connect`) is now
  returned unchanged as documented instead of crashing; double-pooling
  is a no-op.
- Regression test `test_pooled_generic_adapter_no_recursion` with a
  fake generic adapter (live no-override path + injected-override
  path + Mongo unchanged); verified it fails with the exact timeout
  on the old code.

## v1.8.5 — metadata/profiling view + glossary/metric editing in UI
- Sidebar Tables: click a table for full metadata + profiling per
  column — type, PK/FK, PII tag, distinct count (approx labelled)
  and values, null %, min/max, samples, quality; table schema/kind,
  row count, TimeKey/clustering key, indexes, joins, sampled flag.
- Glossary: Edit any term (definition, synonyms, maps_to) and
  + Add term; Metrics: Edit and + Add metric (name, expression,
  definition). Saves via `PUT /api/glossary` / `PUT /api/metrics`
  (new; stdlib + FastAPI), validated (400 on bad input, read-only
  expressions only), stored as human edits so Run All / Run Glossary
  regeneration never overwrites them. Demo copies edit locally.
- All three UI copies updated; tests for API edit roundtrip +
  frontend wiring.

## v1.8.4 — MySQL/TiDB connection fix
- Dockerfile installs `.[mysql]` so PyMySQL ships in the image.
- MySQL DSN URLs (`mysql://user:pass@host:port/db?ssl=true`) are
  parsed into driver kwargs with CA-verified TLS (TiDB Cloud) and
  bounded connect/read/write timeouts; Postgres DSNs likewise
  (`ssl=true` -> `sslmode=require`). Fixes "connection pool
  exhausted" when pointing the deployed app at TiDB.

## v1.8.3 — split large functions, behaviour unchanged
- Every function >60 lines split into single-purpose helpers by pure
  extraction (26 functions across 12 files; largest understand()
  668->42, mock _complex 339->32, compose_sql 270->50,
  _trap_request 252->23, run_preflight 220->33). Now 907 functions,
  none >60 lines (max 58).
- Behaviour identical: selftest 74/74 + demo + eval, all question
  evals unchanged (100, ambiguous 540, scenarios 1013, multiturn
  160, joins/big 52, histogram 12, understanding 100).

## v1.8.2 — value-only follow-ups, no forecast on categorical charts
- "Show retail alone" after a segment breakdown no longer clarifies:
  value-only follow-ups (show X alone / X only / just X / only X /
  filter to X / what about X / and X? / bare X, config
  [followup] value_only_* in understanding.toml) ground X against
  profiled distinct values of the previous dimension, then previous
  tables incl. joins (aliases bangalore->Bengaluru), inheriting
  measure/group. Same-column value replacement never ANDs filters;
  unknown values ("Show Atlantis alone") clarify instead of silently
  returning unfiltered rows.
- Forecast/period-comparison and trend/growth/decline insights only
  for time series (temporal column hint or ordered date/period
  labels, config narrator.toml temporal_column_hints): a categorical
  pie (cities by count) no longer shows a forecast or "decline from
  first to last". Anomalies/top/spread/stable unchanged.
- Multi-turn eval extended with 60 value-only sequences:
  160/160 gold-SQL scored.

## v1.8.1 — top-N dimension + pie chart, conversation follow-ups fixed
- "Top 5 cities and customers count in it. give as graph pie chart" no
  longer returns a bare COUNT(*) total: the noun after top-N is the
  dimension when it names a column (cities -> city), so it groups by
  city, orders by count DESC, LIMIT 5. Explicit chart type (pie/donut/
  bar/line, config vocabulary.chart_types + chart.toml explicit_*)
  always wins over recommender heuristics.
- Conversation context actually applied: the UI never sent a
  session_id, so follow-ups had no previous turn. All UI copies now
  send a stable per-tab session_id (rotated on Clear history); cached
  answers also record a conversation turn.
- Follow-up resolution (config [followup] in understanding.toml):
  break down/details (generic dimension -> real low-cardinality column
  of the previous entity from the catalog), by X dimension switch,
  only/exclude/without, top/bottom/first/last N (replaced in place),
  chart it / pie chart, same but, why/explain (answered from the stored
  turn), more, again/refresh, remove filters. Follow-ups inherit
  entity/measure/filters and are never scope-rejected.
- New multi-turn eval: 100 sequences (breakdown/dimension/filter/
  top-N/chart/why/more/chains), gold-SQL scored: 100/100, wired into
  selftest. Dimension-phrase parsing no longer consumes a following
  "by ..." keyword.

## v1.8.0 — negation/group/top composed questions, scenario matrix, new-DB proof, universal scope guard
- Fixed inverted negation + distinct hijack: "club up … unique values …
  top 10 … places must not be in chennai and bangalore" now returns
  grouped counts by city with `city NOT IN ('Chennai','Bengaluru')`.
  General precedence: explicit negation+group/top beats distinct-sample
  listing; distinct only when explicitly about values. Negation cues,
  club words and place aliases are config (config/understanding.toml).
- Scenario matrix (SCENARIO_MATRIX.md): negation scope, conjunction/
  disjunction, quantifiers, comparisons, ranges, relative/absolute
  time, grouping/ranking/limits, distinct/unique, aggregation choice,
  entity/value ambiguity, multi-sentence accumulation, follow-ups,
  corrections, out-of-scope, write attempts, empty/huge, typos/
  Tanglish/voice — parse rule, precedence, clarify-vs-answer,
  validation per dimension. Combinatorial eval 1013 cases:
  877/1013 -> 1013/1013. Composed eval 100/100 (was 22/100).
- No hardcoding proof: fresh hospital+education schema (patients/
  doctors/appointments/students/courses), Run All + 204 combinatorial
  questions + 3 conversation-context sequences: 204/204, context 3/3.
  Caught and fixed generally: dimension-named table hijack
  (course/courses), single-letter values (grade A/B), synth crashing
  on non-sample schemas.
- Fine-tuning loop: catalog-parameterised scenario families in synth
  generation (any schema generates its own training data, execution-
  filtered); DPO hard negatives include negation inversion
  (NOT IN -> IN). New-schema synth: 210 candidates -> 196 kept,
  160 DPO pairs.
- Universal DB AI Scope Guard adapted into config/scope.toml
  (original rules preserved): database discovery, data retrieval,
  advanced analytics, SQL generation/explain, data quality/profiling,
  visualization/reporting and troubleshooting are IN-SCOPE routed to
  handlers (route/handler on every answer); mutation/DDL, admin ops,
  backup/HA, external actions and general topics are out. Conversation
  intents, logical ops, temporal, context, ambiguity, multilingual,
  security, execution, routing, outcomes, fallback and observability
  sections wired in scope.py/chat.py, category routing tested.
- Narrator/intent expansion: 765 narrator template variants across
  13 categories (top/bottom/anomaly/trend/concentration/compare/
  forecast/empty/stable/spread/growth/decline/followups, Tamil/simple
  wording), new insight types wired in insights.py, intent patterns +
  examples for forecast/anomaly/report/troubleshoot/data-quality/
  followup/correction, config audit additions across chart/synonyms/
  ui/understanding/prompts.
- Evals retained: questions 100/100, ambiguous 540/540,
  understanding 100/100, joins/big 52/52, histogram 12/12.

## v1.7.0 — distinct-values fix, ambiguous-word traps, config separation, 500+ banks
- "Total distinct values in customer order table and list out few" no
  longer returns revenue SUM: distinct-values intent beats total/sum,
  compound table shows distinct counts + few sample values per key
  column for both tables.
- Ambiguous-word traps fixed generally (total/average/top/best/latest/
  list/count/revenue/how much/how many/per/difference/share/unique/
  duplicate/empty/summary/details...), clarify when truly ambiguous.
  Eval: ambiguous 540/540 (was 47/100 on first 100), questions 100/100,
  understanding 100/100, joins/big 52/52, histogram 12/12.
- Rules moved out of code into config/*.toml (understanding, prompts,
  synonyms/Tanglish, scope, intent, chart, narrator, seeds, UI),
  hot-reloaded, validated, per-tenant override in config/tenants/.
  See CONFIG_GUIDE.md audit table.
- 500+ generated+curated banks per category (tools/generate_config_banks.py):
  Tanglish variants 769, operator variants 600, intent examples 640,
  prompt examples 640 (retrieval top-k only), seed patterns 500,
  chart cases 984, ambiguous phrasings 540. Deduped; load <5s tested;
  ask p50 ~72ms local mock.
- Observability: JSON structured logging + log_event fields,
  /api/tenant-metrics, generated API.md, adapter contract tests,
  Mongo explain() parity, dead-import cleanup, mypy tightening for
  config modules. Deferred: splitting understanding.py (1884 lines)
  until trap logic stabilises; few-shot candidate SQL shapes remain
  engine code (templates/seeds are config).


## v1.6.0 — rollout layer: tenants, budgets, accuracy gate, load + 1M-row test
- Tenant isolation end-to-end: per-tenant store file (catalog/glossary/
  metrics/examples/cache/question log/golden physically separate),
  X-Tenant-Id + X-Tenant-Key (hashed at rest), leakage tests.
- Per-tenant rate/daily-question/token/cost budgets enforced (429).
- Golden questions + accuracy per tenant (incl. correct clarifications,
  confident-wrong + clarify rates), dashboard API, onboarding CLI/API
  with >=98% go-live gate. Synonym learning from corrections.
- Distributed cache + scheduler lock wired into chat/scheduler
  (memory default, Redis config-gated, tenant-scoped cache keys).
- Load harness (concurrent simulated users, cache hit rate, p50/p95)
  and eval/bigdata_1m.py (1M rows/table: Run All, latency, guards,
  distinct caps, memory). Stratified profiling sampling fix.
- Thread-local SQLite connections (concurrency bug found by load test).

## v1.5.8 — general question-understanding layer
- Questions are no longer handled pattern-by-pattern: every question is
  parsed into a structured understanding (intent, operation, entity,
  measure, dimension, filters, time range + granularity/interval,
  sort/limit, chart) grounded generically in the connected catalog,
  glossary and profiled distinct values — no hardcoded sample names.
  Paraphrases, typos (fuzzy vocab correction) and Tanglish/Tamil terms
  are normalised before parsing.
- Scope (DB-related or not) is decided from the understanding: a parsed
  operation grounded in the catalog is in-scope however worded; write
  requests, creative/general-knowledge asks and no-catalog-link
  questions never reach SQL generation or the DB.
- Mock mode composes SQL from the understanding (join-graph joins,
  fan-out-safe measure choice, value filters, relative time ranges and
  day/week/month/quarter/year bucketing); complex shapes (anti-joins,
  share/growth windows, two-dimension, distinct, rates, thresholds)
  defer to the specialised composer. Real LLMs receive the parsed
  understanding, return their own in the same schema, and it is
  validated against the catalog (unknown refs dropped).
- Fixes "Show histogram for orders placed last 10 months in interval
  of week bases" (weekly buckets over last 10 months).
- New eval/questions_understanding.jsonl: 100 combinatorial
  paraphrased/composed questions (grouped/filter/time/top-N/
  typo-Tanglish/composed/unwanted), gold-checked row-for-row:
  100/100. Existing evals retained: questions_100 100/100,
  joins/big 52/52, histogram 12/12.

## v1.5.7 — histogram / distribution questions
- "Histogram for customers" (and distribution/spread) no longer
  clarifies with no data in mock mode: numeric column -> equal-width
  buckets (data-driven min/max CTE, FLOOR bucket index, count per
  bucket, optional "N buckets"), date column -> count per
  month/year/day, categorical column -> count per value. Bar chart
  (count as y) in all cases.
- Table-only asks pick a sensible column (numeric measure, else date,
  else low-cardinality dimension — customers -> signup_date by month)
  and state the choice plus an alternative in the explanation;
  clarify with column options only when nothing sensible exists.
- Explicit columns resolve by phrase/token ("order amount" ->
  orders.total_amount, "customer city", "product prices"); router
  sends histogram/distribution/spread to chart intent; real-LLM
  system prompt carries the same bucketing rules.
- New eval/questions_histogram.jsonl (12 gold-SQL cases) wired into
  selftest; questions_100 (100/100) and joins/big (52/52) retained.

## v1.5.6 — more few-shot examples
- Seed examples per table 3 -> **10** diverse execution-verified
  patterns: count, group-by each dimension, distinct count, aggregate
  by dimension, filter by real profiled value, monthly trend,
  avg/min/max, null check, recent rows, top-N, join example. Deduped.
  Sample DB: 5 tables x 10 = 50 seeds (was 15).
- Retrieval per question top 5 -> **8**, with diversity (max 3 per
  table) and context-token-budget awareness (examples section budget;
  over-long examples skipped, never prompt-blowing).
- History mining: fetch limit 500 -> 2,000, approval-queue
  max_candidates 50 -> 200 (approval still required by default).

## v1.5.5 — dynamic suggestions + first-connect preflight
- Suggestion chips are no longer hardcoded: `/api/suggestions` builds
  them from few-shot examples (diverse by table) -> metrics ->
  catalog-derived questions -> generic fallback. All three UI copies
  fetch them; demo chips derive from the demo DB's own tables.
- `ocientai preflight` (alias `doctor`) + `GET /api/preflight`:
  connection, schema discovery (0-tables fails loudly), stored vs
  live metadata freshness, profiling, TimeKey/Clustering coverage,
  huge tables, joins/PK-less fan-out risk, glossary/metrics, few-shot
  counts, completed-query history access + approval queue, mock-vs-
  real model labelling. Never raises, never prints credentials.
- Connection errors are classified (auth/permission/network/driver/
  missing DSN/TLS/database) with plain-English fixes; secrets redacted.
- FIRST_CONNECT.md: audit table of first-time Ocient failure modes and
  false-result risks (handled / degraded / mitigated), exact few-shot
  numbers (seed 3/table, retrieve top 5/question, history only after
  approval), and the recommended first-connect sequence.

## v1.5.4 — live-browser bug fixes
- Question box: ordinary Space now inserts a space explicitly at the
  caret (some browsers/automation dropped it, joining words); NBSP from
  paste/IME normalised to ordinary spaces in the input.
- Server normalises NBSP/tabs/newlines/multiple spaces in questions
  before scope/mock parsing (chat, scope guard, mock provider).
- Exact phrasings fixed: "Which customers never placed a completed
  order?" (anti-join list) and "Month over month revenue growth"
  (monthly growth % via LAG, not total revenue). Both added to
  eval/questions_joins_big.jsonl (now 52/52) with whitespace-variant
  regression tests.

## v1.5.3 — join criteria + big-question eval
- 50 hard questions (eval/questions_joins_big.jsonl +
  run_questions_joins_big.py, local or --live): 25 join-criteria
  (INNER/LEFT/anti/self joins, composite + filtered joins, 2-4 table
  joins, fan-out-safe IN-subquery) and 25 big questions (CTEs,
  subqueries, HAVING, window functions, CASE buckets/tiers, top-N
  per group, month-over-month, cohorts, revenue share %). Gold SQL
  executed against the sample DB, results compared row-for-row.
  Local mock pass rate 8/50 -> 50/50; wired into selftest.
- Mock engine gained a complex-pattern handler; scope guard stemming
  (viewed/purchased/monthly) + strong data-shape detection; filter
  clauses can no longer reference tables outside the join (fixed an
  `m.status` execution crash); eval scorer records crashes as failed
  cases instead of dying.
## v1.5.2 — demo/mock fixes from live Render feedback
- 100-question regression eval (eval/questions_100.jsonl +
  run_questions_100.py, local or --live): 10 unwanted/out-of-scope,
  80 unseen data questions, 10 few-shot. Local mock pass rate went
  81/100 -> 100/100 after fixing write-request scope guard, dimension/
  measure parsing, multi-hop joins, top-N/compare/temporal shapes and
  filter grounding. Wired into selftest.
- Default role is now owner (unmasked); analyst PII masking is opt-in
  ([ai] default_role / OA_DEFAULT_ROLE). Privacy note only for
  restricted roles, in plain language.
- Output guardrail: dates/times stripped before number scanning (no
  more "2025 / -1 / -24" false positives), years and small integers
  allowed, derived/rounded numbers (sums, means, shares, differences)
  accepted; only auto-insights are checked and failures are internal
  (logged), never a scary user warning.
- Mock provider rewritten as a labelled rule-based demo engine: counts,
  revenue/averages, group-by dimensions (incl. cross-table and
  multi-hop joins, e.g. revenue by city/category), top-N by spend,
  value/year filters, monthly trends, comparisons; nonsense questions
  clarify instead of producing nonsense SQL. UI/API label mock mode
  (mock_mode, demo banner).
- Confidence recalibrated after execution with mock pattern confidence,
  so correct demo answers score ~0.9 instead of 0.61. Metric-reuse and
  CTE diagnostics no longer shown as user warnings.

## v1.5.1 — free online deployment
- deploy/huggingface/: Docker Space (Ollama + qwen2.5-coder:3b inside,
  model pulled at build, sample DB + Run All on first boot, port 7860,
  optional OA_API_KEY secret) with Space README frontmatter.
- deploy/render.yaml, deploy/railway.json, deploy/Procfile (app-only;
  free RAM cannot host the model — mock/external OA_LLM_*), root
  Dockerfile honours $PORT and bootstraps sample data.
- deploy/cloudflare-tunnel.md: laptop + tunnel for real-DB mode.
- Pages UI accepts ?backend=<url> (+?key=) saved to localStorage, demo
  fallback preserved; API sends CORS headers (OA_CORS_ORIGINS) with
  preflight support. DEPLOY.md rewritten click-by-click with honest
  free-tier limits (sleep/wake, ephemeral storage, CPU latency).

## v1.5.0 — code health + scale-out options (behaviour unchanged)
- Structure: chat.ask 307->12 lines (pipeline stages over a context
  dataclass), synthdata.generate_candidates 301->20 (per-family helpers,
  byte-identical output), api.make_handler 239->5 (table-driven router),
  cli.main 123->14 (dispatch tables), fastapi create_app 105->11
  (route registrars). Type hints on touched/core code; mypy config +
  `make typecheck` (dev extra).
- No silent `pass` anywhere in src/: logged debug/warning with typed
  context (pool, guardrails, tokens, audit, chat escalation, API).
- Tests: deterministic property/fuzz tests (guardrails, SQL parsing,
  scope guard) + sketches/cache tests; selftest 56/56 files.
- Token streaming: Ollama NDJSON + OpenAI-compatible SSE parsers,
  stream_text/stream_sql with non-streaming fallback; /api/chat/stream
  emits delta events ([scale] stream_tokens).
- Prepared-statement/query-plan cache for generic DB-API (driver handle
  when supported, plan-metadata fallback, LRU + stats).
- Sketches: HyperLogLog distinct + t-digest-lite quantiles (+count-min)
  wired into profiling, labelled approximate ([scale] sketches).
- Scale-out (config-gated, in-memory default, no hard deps): Redis cache
  + scheduler lock adapters (ocientai[redis] extra), materialised
  aggregate cache (explicit enable + DDL rights, safe fallback).
- Asyncio API: opt-in via FastAPI/uvicorn extra ([scale] async_api);
  stdlib threaded server remains the zero-dependency default.

## v1.4.0 — speed, scale, automations (see IMPROVEMENTS.md)
- Performance: DB connection pooling, parallel + incremental profiling
  (fingerprint skip), WAL + indexes + in-memory store caches, BM25
  inverted index + cache, batch embeddings, bounded chat concurrency,
  SSE streaming (`/api/chat/stream`), result pagination, streaming
  CSV/JSON export (`/api/export`), startup pre-warm, `make bench`.
- Data scale: partition-aware sampling (newest TimeKey first), pushdown
  aggregates, approximate counts from catalog stats, per-size sampling
  strategy (exact/sample/sqrt-scaled huge).
- Automations: in-app cron scheduler ([automation]: nightly Run All,
  drift, anomaly, digest, retrain-check; `ocientai schedule`), history
  auto-approve threshold, auto-glossary on drift, generic alert
  webhooks, `/api/ready`, Prometheus `/metrics`, backup/restore CLI.
- Config: new [performance] + [automation] sections; defaults safe
  (scheduler/webhooks off, auto-approve threshold off).

## v1.3.0 — rename to OcientAI + full tests + sidebar UI
- Renamed everything to OcientAI: package `src/ocientai`, CLI `ocientai`
  (legacy alias kept), env `OA_*` primary with legacy-prefix fallback,
  docs/UI/demo/tests. GitHub repo URL updates after rename in repo Settings.
- Tests: 30 unit + 6 integration files added (226 test functions, ~1042
  asserts) under tests/unit + tests/integration; `make test` runs all 53
  files, stdlib coverage estimate 91.4%. Bugs found+fixed: log redaction
  Bearer leak, metric seeding on junction table, history normalise `;`.
- UI: collapsible sidebar (history, saved, tables, metrics, glossary,
  pipeline, settings), mobile overlay, dark/light, Tamil toggle, typing
  indicator, SQL copy; single-file vanilla JS/CSS (~37KB app, ~42KB demo).

## v1.2.1 — refactor: structure, logging, exceptions (no behaviour change)
- Inventoried 318 functions across 51 files; split CLI `build_parser()` from
  `main()`, chat `_generate_with_correction()` / `_critic_round()` from `ask()`.
- New `ocientai.core`: exception hierarchy (Config/Adapter/Guardrail/
  Generation/Execution), structured logging (`[logging]` config, OA_LOG_LEVEL,
  secret/PII redaction), shared util helpers (error payloads, hashing, clamp).
- Logging wired into chat/pipeline/API/CLI/adapters/history-mining; swallowed
  `except: pass` replaced with logged warnings; API errors return {error, code}
  with exception logs. Tests: tests/test_core_refactor.py; selftest 17/17.

## v1.2.0 — FUTURE.md layers feasible now ([future] config)
- **Provenance** on every answer: source tables/columns, SQL, model/provider,
  catalog version, row count, timestamp (API + UI details).
- **Calibrated confidence + abstention**: model+critic+scope+execution+
  grounding signals blended; below `abstain_threshold` -> clarify, never guess.
- **Formal-ish SQL verification**: qualified columns exist, join keys are
  known catalog joins/PK-shaped, aggregation shape, exact metric-definition reuse.
- **Forecast/causal basics**: labelled linear+moving-average forecast, period
  comparison, anomaly explanation (correlation, not proven causation).
- **Proactive anomaly watcher**: `ocientai watch-anomalies`,
  `POST /api/anomaly-check`, `GET /api/alerts` (baseline in store).
- **Differential privacy** (opt-in): Laplace noise (epsilon) on aggregates +
  small-cell suppression.
- **Injection/poisoning defence**: retrieved examples/values sanitised and
  wrapped as untrusted data; feedback rate/duplicate/contradiction checks
  quarantine poisoned feedback; red-team question set in code/tests.
- **Cost/carbon accounting**: per-query tokens/rows/latency + rough CO2
  estimate with budget alerts.
- **Offline/degraded mode**: LLM unreachable -> deterministic template answers
  with banner; metadata questions answered from cached catalog.
- **Canary rollout**: deterministic session bucketing by `canary_percent`,
  `ocientai canary`, `GET /api/canary`; rollback = percent 0.
- **Accessibility + i18n**: ARIA labels/live regions, keyboard-friendly UI,
  Tamil UI toggle.
- **MCP server**: `ocientai mcp` stdio JSON-RPC exposing ask/run_metadata/
  run_all/glossary/metrics/catalog/anomaly_check tools.
- **Bias/fairness check**: warnings on sensitive-attribute grouping/filtering
  without stated justification.

## Unreleased — scope guard, question log, live results, huge-table guards, selftest
- **Scope guard before any DB/LLM work** (`[scope]` config): greetings,
  weather/news/general-knowledge/unrelated-coding and other out-of-scope
  questions get a polite redirect listing the actual tables/metrics — no SQL
  generated, no database query executed. Deterministic rules + catalog/
  glossary relevance score (`relevance_threshold`); ambiguous -> clarify.
- **Question log**: every question stored with intent, scope decision, SQL,
  outcome, latency, session, catalog version and feedback (optional literal
  redaction). Utilised: similar past questions reused as few-shot, repeated
  questions served from semantic cache, `GET /api/question-analytics` +
  `ocientai question-analytics` for unanswered/out-of-scope analytics.
- **Live results**: answers execute against the live DB at ask time
  (`live: true`); cache only within `cache_ttl_seconds`, key includes catalog
  version, and any refresh/drift save clears the cache — no stale answers.
- **Huge-table guards** (`[guards]` config): profiling samples
  (`sample_rows`) instead of full-scanning big tables; distinct counts from a
  sample are scaled estimates labelled `distinct_approx`, distinct values
  stored only under `distinct_value_cap`; queries on tables over
  `huge_table_rows` are blocked for `SELECT *` or missing
  TimeKey/clustering/PK/index filter, plus an EXPLAIN estimated-rows cost
  gate where the adapter supports it. Row limit + timeout always apply.
- **Tests in the repo, one command**: `make test` (zero installs),
  `ocientai selftest` / `make selftest` (suite + demo + eval with pass/fail
  summary), optional pytest and coverage. See TESTING.md.

## Unreleased — per-table few-shot, granular refresh, history mining
- Completed-query history mining (`[history_mining]` config): Ocient
  `sys.completed_queries` + `sys.completed_queries_persistent`, Postgres
  `pg_stat_statements` optional. Filters system/internal/failed, parameterises
  literals for privacy, dedupes by structure, ranks by frequency/recency,
  reverse-generates questions (LLM or deterministic template), human approval
  queue; approved pairs become few-shot + training data tagged
  `source=history` with table tags. CLI `mine-history` / `history-queue` /
  `history-approve|reject`, API `/api/history/*`.
- Run All / Run Glossary now seed execution-verified few-shot examples **per
  table** (`[retrieval] examples_per_table`, default 3: row count,
  aggregate-by-dimension, top-N by dimension; tagged with the table name in
  the store). Sample DB: 5 tables x 3 = 15 examples. Dynamic retrieval per
  question still takes `top_k_examples` (default 5) from the whole pool;
  feedback/approved examples are never overwritten by reseeding.
- Granular refresh, other tables/columns untouched: `ocientai refresh
  table|column|values ...` and `POST /api/refresh/{scope}/{table}[/{column}]`
  (stdlib + FastAPI). Table = metadata+profiling+glossary+metrics+examples for
  that table; column = distinct/null/min/max/values for that column; values =
  distinct/sample/min/max only.
- Drift watcher now refreshes granularly (column-level for changed columns,
  table-level for added tables/columns) and only does a full Run All when
  tables/columns were removed.

## 1.1.0 — AI enhancement layers (all 14, config-gated under [ai])
- Planner/decomposition (CTE plans for complex questions) + critic/verifier
  (unknown tables, fan-out, missing GROUP BY, metric reuse, Ocient cost hints)
  with one correction round before execution.
- Semantic metric layer: seeded canonical metrics in SQLite, human definitions
  win, must-reuse prompt enforcement; GET/PUT /api/metrics.
- Entity linking v2: fuzzy/phonetic value matching + glossary synonyms;
  Tamil/Tanglish normalisation (evvalavu vaadikkaiyaalar -> how many customers).
- Insight narrator (top share, anomalies, trend, concentration — numbers only
  from rows) + follow-up chips; chart recommender from data shape/intent.
- Conversation memory + follow-up resolution, preferences; active-learning
  queue for low-confidence answers (label -> few-shot example automatically).
- Schema drift watcher (`ocientai drift`, POST /api/drift): diff + auto
  re-profile/glossary/metrics on change.
- Small-model-first routing with config escalation model; semantic cache
  (SQLite, TTL); privacy PII masking by role with explained guardrail blocks.
- Voice hooks: STT/TTS adapter interfaces (mock default, Whisper optional),
  POST /api/voice. Multi-DB federation: DuckDB ATTACH when installed, else
  SQLite ATTACH, read-only. Vector store interface: embedded memory default,
  LanceDB optional (`ocientai[vector]`).
- Tokenizer + context budget: per-section token budgets, priority truncation,
  approx/tiktoken/transformers tokenizer, per-request token_usage reporting.
- Eval expansion: golden set auto-grows from approved queries; eval runs
  recorded per model with regression report (`ocientai eval-report`,
  GET /api/eval-report).

## Unreleased — specialised model: Phase 1 + continuous training
- Small-model decision: base is Qwen2.5-Coder-3B-Instruct (7B stretch),
  config-only. Continuous-training loop (`ocientai retrain` / `make
  retrain`): feedback+synthetic -> versioned dataset -> QLoRA -> eval gate
  (promote only on execution-accuracy improvement) -> registry/rollback
  (`model-status`, `model-rollback`).
- Synthetic dataset generator (`ocientai gen-synth` / `make synth`):
  profile-parameterised question->SQL pairs across intents, joins,
  aggregates, TimeKey/Clustering-aware Ocient patterns, paraphrases and
  clarify hard negatives; execution-filtered read-only against the sample DB
  (852 candidates -> 815 kept, 736 train / 79 val, 200 DPO pairs) in
  `training/data/`. See `MODEL_PLAN.md` for timeline/cost/eval gates.

## 1.0.0 — 2026-12-19
- Hardening: API-key auth (`OA_API_KEY`, X-API-Key/Bearer), per-IP rate limiting,
  audit log (`GET /api/audit`) on both stdlib and FastAPI layers.
- Embeddings: optional config-gated hybrid BM25+dense retrieval with reranking
  (Ollama / OpenAI-compatible embedders, automatic BM25 fallback).
- Fine-tuning kit (module 18): SFT + DPO dataset export from approved/feedback
  pairs, `training/train_qlora.py` (config-driven QLoRA, `--check` mode), CLI
  `export-sft` / `export-dpo`, `ocientai[finetune]` extra.
- Generic adapter: primary/foreign keys from information_schema, full column
  profiling (same shape as SQLite), dialect identifier quoting, Postgres
  statement timeout; fake DB-API tests for Ocient/Postgres/MySQL paths.
- Frontend: bar/line/pie charts with type switcher; temporal axes auto-line.
- Eval golden set expanded to 11 questions (execution accuracy 1.0 with mock).
- Docs: real-database connection, security, embeddings, fine-tuning guides.
- Known limits: Ocient/Postgres/MySQL not yet live-tested (needs a real
  connection); CI workflow file cannot be pushed via the GitHub integration.

## 0.1.0 — 2026-12-19
- Project foundation: pyproject, README, LICENSE (Apache-2.0), CI, Makefile, Docker.
- SQLite metadata store: catalog, glossary (versioned, human edits win), examples, history, feedback, runs.
- DB adapters: SQLite (reference), generic DB-API for Ocient/Postgres/MySQL via information_schema
  (+ Ocient TimeKey/Clustering/semantic extras, best-effort). Sample Ocient-like dataset.
- Run Metadata / Profiling (distinct counts + capped values, null %, min/max, samples, PII tags,
  join inference) / Glossary (auto terms/synonyms/metrics) / Run All with seed few-shot examples.
- Retrieval: BM25 schema linking, value grounding, dynamic few-shot; embeddings optional via config.
- LLM adapters: Ollama, OpenAI-compatible/vLLM, deterministic mock. Strict JSON structured output.
- Chat engine: intent router (sql/answer/chart/table/explain/compare/metadata), SQL guardrails
  (read-only, LIMIT, Ocient warnings), execution + self-correction.
- API (stdlib HTTP + optional FastAPI), vanilla-JS frontend with Run buttons and bar charts.
- Feedback learning (approved -> few-shot), eval harness (execution accuracy), SFT export for QLoRA.
