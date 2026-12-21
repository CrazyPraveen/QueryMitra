# OcientAI live rerun v1.13.0 — same held-out 100 + deep follow-up chains
Live https://ocientai.onrender.com mock/mysql. Ready before run: ready=true, 6/6 profiled, few_shots=54, glossary=62. Same 100/order from LIVE_100_QUESTION_REVIEW.md, Q86-100 same session, others fresh. No code fixed, questions NOT added to few-shots.

## Verdict 100: 98 pass / 0 partial / 2 fail (v1.12.0: 94/2/4)
|Category|P/Pa/F|Was|
|---|---|---|
|small|10/0/0|10/0/0|
|medium|20/0/0|19/1/0|
|big|15/0/0|13/1/1|
|unrelated|10/0/0|10/0/0|
|grammar|10/0/0|10/0/0|
|short|10/0/0|10/0/0|
|empty|10/0/0|10/0/0|
|followup|13/0/2|12/0/2|

Transport curl: 100/100 HTTP200, avg 2.72s max 7.73s.
Fixed since v1.12: Q14 redundant HAVING gone (count 107893), Q21 GROUP BY pu_location_id only (top 132=145240), Q38 no nonsense chart (7.85098%, avg_with 74.294, avg_without 22.590), Q44 peak hour executes (7 rows, dow0 hour13 count22490).

## Failures exact (fix loop)
1. Q96 "monthly taxi trips" after Q86-95 chain: decision=ambiguous/bare_unknown "short turn grounds to nothing", clarify "Should that change the previous result (sum fare by payment type top 2 — follow-up: only 1 vendor id) or start a new question?" Expected NEW question: taxi trips grouped by month. Same failure as v1.12 — granularity+entity complete short question still not recognised as new when anchor is a different measure/table context.
2. Q97 "weekly instead" after Q96 clarify: slot-gate clarify "understood grouping by 'payment_type' is not in the SQL GROUP BY; understood week granularity is not in the SQL; understood sort desc is not in the SQL ORDER BY". Expected weekly taxi trips (granularity switch from monthly intent). Knock-on: Q98 "only January" then applied to old Q94 anchor (vendor_id=1, payment_type, LIMIT2) — graded pass per v1.12 convention, but semantically chain already derailed at Q96/97.

## Deep follow-up chains: 41 pass / 0 partial / 1 fail (42 turns; v1.12: 29/4/9)
Note: exact chain wording was not recorded in v1.12 report; chains reconstructed from its turn summaries (A sentence 11, B taxi 10, C one-word 10, D reset 7, E chip-select 4).
- A sentence 11: 11/0/0. Remove segment filter drops retail, break down by segment regroups, Show tables = metadata new (user bug fixed).
- B taxi 10: 10/0/0. Remove vendor filter drops vendor_id=1, keeps January.
- C one-word 10: 10/0/0. Wholesale replaces retail (no IN), tables/schema = metadata new.
- D reset 7: 7/0/0. Start over/reset/forget that clear context, show tables metadata, customers? = count 120000 new.
- E chip-select 4: 3/0/1. Chips evolve (applied 'Only Coimbatore' no longer offered), chart it works. FAIL E3: manually repeating applied chip "Only Coimbatore" -> generic clarify "could not map that question to the schema" instead of idempotent no-op/same result.

## Failure classes for fix loop (general, no few-shot add)
1. Decision: short complete entity+granularity question ("monthly taxi trips") = NEW, even after unrelated anchor; granularity words + catalog entity noun must ground, not bare_unknown.
2. Granularity switch after clarify/failed turn: "weekly instead" must rebuild from intended monthly question, not slot-gate against stale anchor grouping/sort.
3. Applied-chip repeat idempotence: repeating an already-applied constraint = same result/no-op answer, never generic schema clarify.
