# OcientAI Rollout Readiness — 10 Businesses × 1M Users

Prepared 19 Dec 2026, following Praveen's question: everyone uses their own
wording — what are the other challenges at 10 businesses × 1M users each,
and how do we treat them to reach 98% accurate results?

**Verdict up front:** 98% is reachable, but only with (1) a real LLM
connected, (2) an approved per-business semantic layer, and (3) golden
evals per business. Mock/rule mode will not get there on free-form wording.
No single feature does it — accuracy is a pipeline property.

## What "98% accurate" must mean (define before measuring)

Count a question as correct when any of these holds:
- The returned result matches the gold result (execution accuracy), or
- The system asks a clarifying question when the question is genuinely
  ambiguous, or abstains/redirects when it is out of scope.

Count separately, and weight worst: **confident wrong answers**. Target:
≥98% correct-or-correctly-clarified, <0.5% confident-wrong, measured
per business (never averaged across businesses — one bad tenant hides
inside a good average).

## Challenge map and treatment

### 1. Wording diversity
Slang, typos, Tanglish/Hindi-English, voice-transcript errors, per-business
abbreviations (SKU, MRP, ward, claim), each user's own phrasing.
*Treatment (mostly built):* understanding layer parses any wording into
structured slots (intent, entity, measure, dimension, filters, time,
chart, confidence) grounded in that business's catalog/glossary/profiled
values — no hardcoded wording. Corrections and thumbs-down become glossary
synonyms + few-shot examples, so each business's dialect is learned, not
programmed. LLM fills the same slot schema; validation rejects slots that
don't exist in the catalog.

### 2. Same word, different meaning per business
"Revenue" gross vs net, "customer" buyer vs account, fiscal year, "active"
defined five ways. This is the biggest silent-error source.
*Treatment:* per-tenant semantic layer — metrics, glossary, synonyms,
default filters defined once, human-approved, versioned. The model must
reuse approved definitions instead of inventing them. Tenant metadata,
glossary, examples and cache are fully isolated; no cross-tenant learning
on raw data, ever.

### 3. Ambiguity
"Top customers" by revenue or orders? "Last month" calendar or 30 days?
*Treatment:* confidence per slot; below threshold, one-tap clarify options
instead of guessing. A clarifying question is a correct outcome; a wrong
guess is the failure. Track clarify rate per business — too high means the
semantic layer needs defaults, too low with errors means thresholds are lax.

### 4. Schema mess
Cryptic columns (`amt_2`, `flg_x`), no FKs, duplicate/legacy tables,
views vs tables, undocumented status codes.
*Treatment:* auto metadata + profiling + inferred joins + auto-glossary,
then a preflight/onboarding report the business owner approves once:
key tables, metric definitions, status-code meanings, PII columns.
Onboarding approval is the one human step that buys most of the accuracy.

### 5. False-but-plausible SQL
Fan-out double-counting on joins, wrong join path, missing status filter,
timezone/date-boundary errors, currency/unit mixing.
*Treatment:* SELECT-only guardrails, fan-out-safe measure choice, metric
reuse from semantic layer, TimeKey/Clustering-Key filter checks (Ocient),
result-shape verification against intent, narration numbers must exist in
result rows, provenance + SQL shown. Golden eval per business (below)
catches regressions before users do.

### 6. Scale and cost (the 10M-user maths)
10M registered users is not 10M simultaneous. Planning assumptions to
replace with real numbers per business:
- 5–10% daily active → 500k–1M DAU across all 10 businesses
- ~3 questions/DAU/day → 1.5–3M questions/day
- Average ≈ 17–35 questions/sec; peak hour ≈ 3–4× average → ~60–140/sec
*Treatment:* semantic cache first — business questions repeat heavily, so
a 60–80% cache hit rate cuts LLM calls to roughly 15–50/sec at peak.
Small-model-first routing (3B specialised model; escalate only low-
confidence/complex), schema linking so prompts stay short, per-tenant
rate and cost budgets, row/timeout caps, EXPLAIN cost gate before running
expensive SQL, read replicas so chatbot load never touches production OLTP.
Cost per question = (uncached share) × (prompt+output tokens) × model
price — measure it per tenant weekly; cache hit rate is the lever.

### 7. Security and privacy
Tenant isolation, PII in results, row-level access (a branch manager must
not see other branches), prompt injection through data values, audit.
*Treatment:* read-only DB user per tenant, SELECT-only enforcement,
role-based column masking + row filters injected server-side (never left
to the model), PII values not stored in profiling, injection defence on
retrieved values, full audit log of question → understanding → SQL →
result shape.

### 8. Drift
Schema changes, new status values, metric redefinitions, model/prompt
updates silently changing behaviour.
*Treatment:* catalog versioning + drift watcher (new/renamed columns, new
distinct values), cache invalidation on catalog change, eval gate before
any model/prompt promotion, one-command rollback. Every real failure
becomes a regression case in that business's golden set.

### 9. Trust and adoption
Users forgive "I need clarification"; they don't forgive two confident
wrong numbers.
*Treatment:* show SQL + provenance + confidence, "why this answer",
feedback button on every answer, abstain when unsure, publish per-business
accuracy weekly to the business owner. Accuracy is a sales asset — report
it, don't hide it.

## Per-business onboarding checklist (repeat ×10)

1. Connect read-only DB user; run Metadata + Profiling + Glossary (Run All).
2. Preflight report reviewed with owner: key tables, cryptic columns,
   status codes, PII, TimeKey/Clustering keys.
3. Semantic layer approved: top 10–20 metrics defined (revenue, active
   customer, …), synonyms/abbreviations added, default filters set.
4. Golden set built: 50–100 real questions with known-correct results,
   supplied/approved by the business. Must pass ≥98% before go-live.
5. Access rules set: roles, row filters, masked columns, rate/cost budget.
6. Pilot: 50–200 users, 2 weeks. Review every thumbs-down and every
   clarify; feed corrections into glossary/few-shots; re-run golden set.
7. Go-live gate: golden ≥98%, confident-wrong <0.5% in pilot sample,
   p95 latency and cost/question within budget.
8. Weekly: accuracy sample (human-reviewed), clarify rate, cache hit rate,
   cost per tenant, drift report. Monthly: golden set refresh.

## Phased rollout (don't launch 10 at once)

- **Phase 0 (now):** connect a real free small-model API; live-test on one
  real database (Ocient/Postgres/MySQL) — adapters are unit-tested, not
  yet live-tested.
- **Phase 1:** 1 pilot business, 50–200 users. Prove onboarding checklist
  and 98% gate end to end.
- **Phase 2:** 3 businesses, different domains (e.g. retail, clinic,
  logistics) — proves wording/semantics generalise, not just one schema.
- **Phase 3:** remaining businesses in waves of 2–3, each through the same
  checklist and gate. No business skips the golden set.
- **Throughout:** specialised 3B model retraining on execution-verified
  examples (pipeline exists; first GPU run still pending), eval-gated.

## What is already built vs still needed

Built (v1.5.8): general understanding layer grounded in catalog/glossary/
profiled values, typo + Tanglish normalisation, dynamic suggestion chips,
few-shot seeding/retrieval, preflight/doctor, SELECT-only + index/TimeKey
guards, evals (100/100 general, 52/52 joins/big, 12/12 histogram, 100/100
combinatorial paraphrases), training-data pipeline with eval gate/rollback.

Built (v1.6.0, rollout layer): tenant isolation end-to-end — each tenant
has its own store file (catalog/glossary/metrics/examples/cache/question
log/golden never mix), `X-Tenant-Id` + hashed `X-Tenant-Key` auth,
cross-tenant leakage tests; per-tenant rate/daily-question/token/cost
budgets enforced before work (HTTP 429); per-tenant golden questions +
accuracy measurement (accuracy incl. correct clarifications,
confident-wrong rate, clarify rate) with dashboard API; onboarding
CLI/API (create tenant -> preflight -> Run All -> golden gate >=98% and
confident-wrong <=0.5% before go-live); synonym learning from
corrections/feedback (tenant-local); distributed cache + scheduler lock
wired into chat/scheduler (in-memory default, Redis config-gated);
concurrent load harness (50 simulated users x 4 questions locally:
260 qps, p50 165ms, p95 307ms, 95% cache hits, 0 errors — mock/sample
DB on one machine, NOT a production topology test); 1M-rows-per-table
local test (`eval/bigdata_1m.py`: 5 tables x 1,000,000 rows, 294MB
SQLite, Run All 16.6s, question p50 ~0.1s cached / p95 ~1.2s first-run
joins, peak RSS 52MB, distinct caps respected, SELECT * + write guards
verified; stratified sampling fixed after newest-only sampling skewed
distinct values).

Still needed for 98% at 1-crore scale: real LLM connected (mock mode
today — the biggest accuracy blocker), first live DB test (Ocient),
first GPU training run, production load test on deployed topology
(replicas + Redis + real LLM/DB at 60-140 req/sec peak), SSO/row-level
access per end-user, billing, per-tenant DB connection routing (tenants
currently share the configured adapter; metadata/semantics are isolated,
source DBs are not yet per-tenant), weekly accuracy reporting cadence.

## Honest limits

- 98% includes correct clarifications; pure first-shot answer accuracy
  will be lower, and that is the right trade.
- The residual ~2% is genuine ambiguity and undocumented business rules —
  handled by clarifying and by onboarding approval, not by a bigger model.
- Accuracy is per business and decays without the weekly loop; it is an
  operating discipline, not a launch milestone.
