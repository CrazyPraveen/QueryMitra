# OcientAI live rerun v1.12.0 — same held-out 100 + deep follow-up chains
Live https://ocientai.onrender.com mock/mysql. Ready: ready=true, 6/6 profiled, few_shots=54, glossary=62. Same 100/order, Q86-100 same session. No code fixed, questions NOT added to few-shots.

## Verdict 100: 94 pass / 2 partial / 4 fail (v1.11.0: 81/6/13)
|Category|P/Pa/F|Was|
|---|---|---|
|small|10/0/0|10/0/0|
|medium|19/1/0|15/0/5|
|big|13/1/1|8/2/5|
|unrelated|10/0/0|10/0/0|
|grammar|10/0/0|8/0/2|
|short|10/0/0|10/0/0|
|empty|10/0/0|8/1/1|
|followup|12/0/2|12/3/0|

Transport curl: 100/100 HTTP200, avg 1.31s max 5.9s. NOTE first urllib pass: only 35/100 complete, 65 IncompleteRead/Remote-closed — curl/browser path fine, investigate client/proxy chunked framing; not counted in grade.

## Failures exact (fix loop)
1. Q21 top 10 pickup locations: CONFIDENT-WRONG still — GROUP BY pu_location_id, trip_id LIMIT 10, count=1 rows. Trip/entity id must never join grouping unless asked.
2. Q44 peak hour by day of week: SQL composed but execution OperationalError, no answer (window GROUP BY DAYOFWEEK-1/HOUR alias issue in MySQL/TiDB).
3. Q96 monthly taxi trips (after taxi chain): decision=ambiguous clarify instead of NEW question group-by-month. Complete entity+granularity = new.
4. Q97 weekly instead (after Q96 clarify): slot-gate clarify, grouping payment_type/week not composed. Granularity switch must rebuild from anchor or monthly anchor.
Partials: Q14 redundant HAVING COUNT(*)>3 (count correct 107893); Q38 SQL correct, chart pie x=percentage nonsense.

## Deep follow-up chains: 29 pass / 4 partial / 9 fail (42 turns)
- A sentence 10+1: 8/0/3. Pass only-retail/pie/asc/top3/wholesale/bar/why. FAIL A6 remove segment filter (retail filter kept), A7 break down by segment (clarify, segment not in GROUP BY), A11 Show tables (decision followup/value_only, repeats previous SQL — USER BUG reproduced).
- B taxi 10: 9/0/1. Pass vendor/total/add-tip/top2/January/chart/asc/new-question reset. FAIL B9 remove vendor filter (vendor_id=1 kept).
- C one-word 10: 7/1/2. Pass retail/pie/ascending/top2/bar/why. Partial C6 wholesale -> segment IN (retail,wholesale) instead of replace. FAIL C9 tables, C10 schema -> ambiguous clarify.
- D reset 7: 3/1/3. Pass new question:/forget that. Partial D2 start over generic clarify. FAIL D3 show tables repeats previous, D6 reset clarify, D7 customers? clarify instead of new short question.
- E chip-select 4: 2/2/0. Chip 'Only Coimbatore' applies correctly, but chips never evolve — same chip offered/applied loop.

## Failure classes for fix loop (general, no few-shot add)
1. BARE METADATA = NEW always: tables/show tables/schema/list tables after any chain -> metadata tables list, never followup/ambiguous. (User bug)
2. Remove-filter transform broken at depth >=6 / wrapped ranked SQL: remove segment/vendor filter must drop that WHERE slot, keep others.
3. Breakdown dimension switch at depth: break down by <col> must regroup anchor.
4. Decision: complete new entity+granularity (monthly taxi trips), bare table noun (customers?), reset/start over = new/reset, not ambiguous.
5. Grouping: never add id/trip_id to GROUP BY for top-N dimension.
6. Window peak-per-group MySQL execution: fix alias/group expression, test TiDB dialect.
7. Value-only replace vs accumulate: wholesale after retail = replace same-column filter.
8. Chips must regenerate from new result/state, exclude already-applied chip.
9. Chart sanity: no pie on single-row percentage; redundant HAVING from filter threshold.
