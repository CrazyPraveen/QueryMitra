# Config audit — moved to config vs kept in code (v1.10.1)

Rule: thresholds, limits, cue lists, templates, defaults and feature
flags live in `config/*.toml`; code keeps logic, algorithms, protocol
constants and safety invariants. All values below are the previous
in-code defaults — behaviour identical. `config/tuning.toml` is
hot-reloaded (mtime) and per-tenant overridable
(`config/tenants/<tenant>.tuning.toml`, deep-merged) via
`services/rules_config.load_rules`; `services/tuning.tune*` type-validates
against the call-site default and raises `ConfigError` on a bad edit.
Regex values (`*_pattern`) are compile-validated on load.

## Already in config before this pass
- `config/app.toml`: LLM/provider/model, DB adapter, row/time limits,
  profiling caps, retrieval top-k, security/rate/audit, finetune,
  training loop, `[ai]` feature flags + cache TTL + confidence
  threshold, history mining, scope threshold, huge-table guards,
  `[future]` flags/thresholds, performance, automation schedules/
  retries/webhook, scale/cache/scheduler-lock, tenants gates,
  `[improvements]` flags/SSO.
- `config/understanding.toml`: vocabulary, precedence, thresholds.
- `config/scope.toml`, `intent.toml`, `chart.toml`, `narrator.toml`,
  `prompts.toml`, `synonyms.toml`, `seeds.toml`, `ui.toml`: cue banks,
  templates, seed patterns, UI text (500+ entries each where applicable).

## Moved in this pass → `config/tuning.toml`
| Section | From | What |
|---|---|---|
| `[retrieval]` | services/retrieval.py | BM25 k1/b, index cache size, distinct-value caps in doc/prompt, glossary cap, grounding min length, max examples/table, stop words |
| `[scope]` | services/scope.py | distinct scan cap, min token length, capability list caps, ambiguous/clarify/in-scope scores, signals shown, threshold floor, vague/data-word cutoffs, default threshold, stem variants |
| `[confidence]` | services/future.py | critic base/penalty, execution/grounding signal values, blend weights |
| `[forecast]` | services/future.py | default periods, min points, period-comparison min, anomaly z/threshold/high multiplier |
| `[privacy]` | services/future.py | sanitise/wrap limits, DP min cell, injection + sensitive + fairness patterns, red-team questions, offline dimension/amount hints |
| `[feedback]` | services/future.py | max/hour, repeat-quarantine count |
| `[cost]` | services/future.py | kWh coefficients, grid CO2 factor |
| `[suggestions]` | services/suggestions.py | default/max limit, metric/catalog/glossary caps, dimension distinct range, generic fallback questions |
| `[planner]` | services/planner.py | complex + follow-up regex cues |
| `[tokens]` | services/tokens.py | chars/token, word factor, per-section budgets, drop order |
| `[tenants]` | services/tenants.py | default rate/daily/token/cost budgets |
| `[history]` | services/history_mining.py | system/failed marker lists |
| `[mock]` | adapters/mock_llm.py | revenue/measure/dimension/date hint lists, numeric types, histogram words |
| `[pipeline]` | services/pipeline.py | numeric/text types, dimension hints, PII patterns, business-synonym catalog triggers |
| `[bench]` | services/bench.py | benchmark question templates |
| `[sketches]` | services/sketches.py | default quantiles |
| `[security]` | services/security.py | rate-limit window seconds |
| `[export]` | services/export.py | default/max page size, CSV chunk rows |
| `[automation]` | services/automation.py | scheduler tick, webhook timeout defaults |
| `[adapters]` | adapters/pool, embeddings, mongo_db | pool size/timeout, embeddings timeout, Mongo sample/distinct/sample caps + server-selection timeout |
| `[cache]` | (declared) | default/aggcache TTL reference values; live TTL still read from app.toml `[ai] cache_ttl_seconds` / `[scale]` |

## Kept in code, and why
- **Algorithms/maths**: BM25 idf smoothing (+0.5), sketch precision/
  hash constants, Laplace DP formula, forecast regression, token
  estimation structure — changing these is a code change, not tuning.
- **Protocol/standards**: HTTP status codes, JSON-RPC error codes,
  SQL dialect quoting/LIMIT-TOP-FETCH rules, Mongo read-only stage
  allow-list and operator mapping, driver names/aliases, system-schema
  names — external contracts, not preferences.
- **Safety invariants**: read-only SELECT guard, forbidden-DDL regex,
  tenant-id format, identifier validation, SSO fail-closed — must not
  be weakened by a config edit.
- **Structural constants**: 0/1/2 indexing, rounding places, date
  parsing formats, month names, AST operator maps (sandbox).
- **Sample/demo data**: `services/sample.py`, eval fixtures, training
  JSONL — labelled regression material by design; generators are
  catalog-derived.
- **In-code defaults at tune() call sites**: fallback only if the
  config file/section is deleted; config wins when present.
- **Secrets**: never in config — env/Secure Vault only (SSO secret is
  an env-var *name* in app.toml).

## Not moved (known remainder)
- Mock/understanding composed-SQL shape limits (small integers inside
  query composition) and synthdata family parameters: logic-shaped,
  moving them risks behaviour drift for no operator benefit.
- UI copy in static/index.html beyond `config/ui.toml` keys already
  wired; chart colours/layout in JS.
- Adapter catalog-query SQL per dialect (information_schema/SYSCAT/
  sys.*): vendor contract, reviewed as code.
