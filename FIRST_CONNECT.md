# First real-database connection: failure modes & false-result risks

Run this before asking your first question against a real database
(Ocient first, same checks for Postgres/MySQL/Db2/SQL Server/MongoDB):

```bash
ocientai preflight        # alias: ocientai doctor
# or: GET /api/preflight
```

It never mutates anything and never prints credentials. Each check is
`ok / warn / fail` with a fix. `ready_for_questions` is true only when
the connection works **and** a stored catalog exists.

## Audit table

| First-time failure / false-result risk | Handled? | How |
|---|---|---|
| Wrong host/port, firewall/VPN, server down | ✅ | Friendly classified error (`network`) + fix; preflight `connection` check |
| Wrong username/password, locked account | ✅ | Classified `auth` error; credentials redacted in every message |
| Driver not installed (pyocient etc.) | ✅ | Classified `driver_missing` with exact `pip install 'ocientai[ocient]'` |
| DSN env var missing | ✅ | Classified `missing_dsn`; names the env var, never a value |
| Connected but 0 tables visible (wrong DB / no grants) | ✅ | Preflight `schema_discovery` **fails** loudly instead of answering from nothing |
| `information_schema` permission denied | ✅ | Classified `permission` with grant guidance |
| Ocient `sys` catalog unavailable (no TimeKey/Clustering) | ⚠️ degraded | Best-effort fetch; preflight warns, key-filter guards weaken, row/timeout caps still apply |
| Tables without TimeKey/Clustering Key | ⚠️ warned | Preflight coverage count; huge-table queries still capped/blocked |
| Huge tables (≥10M rows default) | ✅ | `SELECT *` blocked, key filter required, profiling sampled, distinct counts labelled estimates, EXPLAIN cost gate |
| Dialect differences (LIMIT/TOP/FETCH FIRST, quoting, statement timeout) | ✅ | Dialect-aware limit/quoting in adapter + guardrails; dialect named in preflight + LLM prompt |
| Literal case/spelling mismatch (`'chennai'` vs `'Chennai'`) → empty result | ⚠️ mitigated | Profiling stores capped distinct values; value grounding matches real values. Unprofiled columns can't ground — preflight warns |
| Join fan-out double-counting | ⚠️ mitigated | Declared+inferred join graph, critic warns on aggregate-over-join without GROUP BY, preflight lists PK-less tables. Not a proof — check SQL in provenance |
| Stale metadata after schema change | ✅ | Catalog versioning, cache invalidation on refresh, drift watcher, preflight live-vs-stored table diff |
| Mock/demo mode mistaken for real AI | ✅ | UI banner, `mock_mode` in API/health/preflight, preflight warns with exact env vars to connect a model |
| Completed-query history unreadable (Ocient `sys.completed_queries`, needs VIEW QUERIES) | ⚠️ degraded | Mining queues nothing, preflight warns; seeds/feedback still work |
| History-mined SQL becoming few-shot unreviewed | ✅ | Human approval queue by default (`auto_approve=false`); preflight warns if auto-approve is on; literals parameterised before storing |
| Suggestion chips hardcoded to sample schema | ✅ fixed | Chips now come from `/api/suggestions`: few-shot questions → metrics → catalog-derived → generic fallback. No table names in UI code |
| PII columns in results | ✅ | PII tagging at profiling, role-based masking (owner unmasked, analyst masked), values not stored for PII columns |
| LLM inventing tables/columns/metrics | ⚠️ mitigated | Schema linking (only real tables sent), AST verification, critic, guardrails, abstain below confidence threshold, provenance on every answer |

⚠️ = handled by detection/warning/degradation, not elimination. The
remaining false-result risk is real: always read the generated SQL and
provenance on a new database until eval accuracy on *your* questions
is proven.

## Few-shot examples: exact numbers

- **Seeded:** up to **10 diverse execution-verified examples per
  table** (`[retrieval] examples_per_table = 10`, env
  `OA_EXAMPLES_PER_TABLE`), created on Run All / Run Glossary.
  Patterns: count, group-by each dimension, distinct count, aggregate
  by dimension, filter by a real profiled value, monthly time trend,
  avg/min/max stats, null check, recent rows, top-N by measure, and a
  join example. A 5-table DB → up to 50 seeds; fewer if a table lacks
  suitable columns or a candidate fails execution. Deduped;
  reseeding replaces seeds only.
- **Retrieved per question:** top **8** (`top_k_examples = 8`) most
  relevant from the whole pool — not 8 per table — with diversity
  (max 3 per table) and a token budget (examples section of the
  context window), so more examples never blow the prompt.
- **History-mined:** `mine-history` fetches up to 2,000 recent
  completed queries, queues up to 200 candidates; **only approved** candidates
  become few-shot examples (tagged `source=history`, one row per table
  in the query). Pending/rejected candidates are never used.
- **Feedback:** thumbs-up/approved answers are added as examples
  (`source=approved`/`feedback`) and survive reseeding.
- Preflight and `/api/suggestions` report the live counts by source
  and by table.

## Recommended first-connect sequence

1. Create a **read-only** DB user; grant SELECT + `information_schema`
   (+ Ocient `sys` read / VIEW QUERIES if you want keys + history).
2. Set `OA_DB_ADAPTER=ocient`, `OA_DB_DSN=...`, connect a real model
   (`OA_LLM_PROVIDER/BASE_URL/MODEL`) — mock mode cannot answer real
   schema questions.
3. `ocientai preflight` → fix every `fail`, read every `warn`.
4. Run All → preflight again (profiling/glossary/examples should be ok).
5. `ocientai mine-history` → review `history-queue` → approve good ones.
6. Ask 10 known-answer questions; compare SQL + rows before trusting it.
