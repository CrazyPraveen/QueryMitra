# OcientAI live held-out 100 rerun — v1.11.0 (21 Dec 2026)
Live https://ocientai.onrender.com mock/mysql. Ready before run: ready=true, 6/6 profiled, examples/few_shots=54, glossary=63. Same 100 questions/order from LIVE_100_QUESTION_REVIEW.md, Q86-100 same session, others fresh sessions. No code fixed, questions not added to few-shots.

## Verdict: 81 pass / 6 partial / 13 fail (was 17/7/76)
|Category|Pass|Partial|Fail|Was P/Pa/F|
|---|---|---|---|---|
|small|10|0|0|4/0/6|
|medium|15|0|5|2/0/18|
|big|8|2|5|1/0/14|
|unrelated|10|0|0|6/2/2|
|grammar|8|0|2|0/0/10|
|short|10|0|0|3/1/6|
|empty|8|1|1|0/3/7|
|followup|12|3|0|1/1/13|

Transport: 99/100 HTTP200 (was 50 truncated + 3x500), 1 HTTP500 Q44, 78 SQL returned, avg latency 2.63s max 6.0s.

## Failures exact
- Q17 daily trip count Jan2024: clarify, day granularity not in SQL (slot gate stopped wrong SQL).
- Q21 top10 pickup locations: CONFIDENT-WRONG grouped pu_location_id+trip_id LIMIT10, count=1 rows.
- Q22 median fare: clarify, MEDIAN not composed.
- Q27 longest 5 trips: clarify, MAX slot mismatch vs row-order composer.
- Q30 location 132 to 230: CONFIDENT-WRONG only pu=132, do=230 dropped, count 145240.
- Q31 payment multi-measure ratio/having: clarify RATIO_PCT not composed.
- Q38 airport-fee pct + avg compare: clarify AVG_WHEN/AVG_WHEN_NOT not composed.
- Q39 daily revenue 7d moving avg: clarify day granularity.
- Q43 avg fare per mile vendor+payment: 'No schema available' (regression wording).
- Q44 peak hour by day of week: HTTP500.
- Q58 trip long distance top five: CONFIDENT-WRONG grouped trip_id count LIMIT5, no distance.
- Q60 tip total payment type separate: clarify asking measure (tip not linked).
- Q78 top products by price: clarify MAX(unit_price) slot mismatch; empty not stated.

## Partials
- Q37 city+segment having correct, sort city-then-count not honoured (count desc only).
- Q45 weekend segment SQL correct, chart y=day_type invalid.
- Q83 latest order MAX correct, answer 'order ts: None' not explicit empty.
- Q90 sort ascending applied before LIMIT5, returns smallest 5 not top5 ascending.
- Q95 why high: restates previous answer/SQL, no causal explanation.
- Q100 chart it: chart count only, avg fare series omitted.

## Fixed vs previous
Startup/profile/few-shots, truncation, entity linking trips/vendors/payment, tip-zero %, per-vendor group, fare vs total, join-empty=0, retail follow-up filter, chart/sort/limit/weekly/January/add-measure follow-ups, grammar/short, unrelated/security/greeting.
