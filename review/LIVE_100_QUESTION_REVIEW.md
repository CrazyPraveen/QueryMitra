# OcientAI live 100-question review — v1.10.1 (20 Dec 2026 night)
Live https://ocientai.onrender.com mock/mysql, 6 tables, catalog unprofiled, few_shots=0 after deploy. 100 NEW questions via /api/chat (UI backend), follow-ups same session. No code fixed.

## Verdict: FAIL overall — 17 pass / 7 partial / 76 fail
|Category|Pass|Partial|Fail|
|---|---|---|---|
|small|4|0|6|
|medium|2|0|18|
|big|1|0|14|
|unrelated|6|2|2|
|grammar|0|0|10|
|short|3|1|6|
|empty|0|3|7|
|followup|1|1|13|

First pass transport: 50 truncated/closed responses, 3 HTTP500, 18 'No schema available' clarifies, only 13 SQL returned. Retry of 70 failures mostly reproduced. Avg latency 1.68s max 5.11s (successful only misleading).

## Critical wrong/confident answers
- Q20 tip-zero % -> SUM(tip) 9,889,600 conf .85. Q28 per-vendor -> ungrouped AVG. Q33 above/below avg -> AVG(distance) only. Q37 city+segment having -> city only ASC LIMIT5. Q59 top segment -> total customers. Q60 tip by payment -> SUM(payment_type). Q81 customers who placed orders -> 120,000 (join ignored, orders empty). Q87 only retail -> filter NOT applied, same counts. Q91 avg fare -> AVG(total_amount). Q94 top2 followup -> ungrouped avg. Q99 'add average fare' -> treated as mutation refusal.
- Q2 count taxi trips / Q8 vendors / Q10 payment types / Q21 pickup locations: 'No schema available' despite catalog present — entity alias/value linking fails when table not named exactly; also suggests catalog/profile not loaded in chat path after deploy (few_shots=0, distinct values empty).
- Follow-up chains mostly broken: 86 pass, 87 filter ignored, 88/90/97/98/100 context lost, 99 mutation false-positive.
- Big questions: 1/15 pass. Multi-measure, ratio, window, moving avg, growth, weekday/weekend, buckets -> clarify/500/wrong single aggregate.
- Empty tables: 0/10 pass; join-empty confident wrong is worst.
- Unrelated best: 6/10, mutation/DDL refused, but password Q54 transport fail, stock Q52 no-schema instead redirect, greeting/translate generic clarify.
- Grammar 0/10, short 3/10.

## What needs fixing (general classes, not done)
1. P0 server stability: truncated responses/IncompleteRead 50%, HTTP500 Q13/22/36 — investigate worker crash/OOM/content-length/keepalive, Render logs; UI would show broken.
2. P0 startup: Run All/profile/few-shot not populated after deploy; chat says no schema intermittently — prewarm must complete/verify before ready, ready check must include profiled catalog.
3. P0 confident-wrong guard: validate every slot (group/filter/join/measure) present in SQL else clarify; Q20/28/33/59/60/81/87/91.
4. Entity linking: trips->nyc_yellow_taxi, vendors/payment types/pickup locations -> columns, fare != total_amount.
5. Follow-up state: preserve slots, apply/remove filter, chart/sort/limit transforms, 'add <measure>' not mutation.
6. Big-query composer: multi-measure+ratio+having, window rank, moving avg, growth, weekday/weekend, histogram buckets, median.
7. Empty/join semantics + metadata empty-tables answer.
8. Grammar/short: word-order robust slot extraction.

## All 100
|#|Cat|Verdict|Question|Expected|SQL|Answer/retry|
|---|---|---|---|---|---|---|
|1|small|PASS|how many customers total|COUNT customers=120000|SELECT COUNT(*) AS total FROM customers|total: 120000|
|2|small|FAIL|count taxi trips|COUNT nyc_yellow_taxi|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|3|small|FAIL|list cities|distinct city|-|IncompleteRead(815 bytes read) Retry: intent=clarify sql=- ans=Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a tota|
|4|small|FAIL|average fare amount|AVG fare_amount taxi|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(3612 bytes read)|
|5|small|FAIL|max trip distance|MAX trip_distance|-|Remote end closed connection without response Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|6|small|PASS|customers by segment|group segment count|-|IncompleteRead(5234 bytes read) Retry: intent=answer sql=SELECT segment AS segment, COUNT(*) AS count FROM customers GROUP BY segment ORDER BY count DESC ans=3 row(s). Top result: segment=retail, count=40000.|
|7|small|PASS|total tip amount|SUM tip_amount|-|Remote end closed connection without response Retry: intent=answer sql=SELECT SUM(tip_amount) AS total FROM nyc_yellow_taxi ans=total: 9889600.310002286|
|8|small|FAIL|how many vendors|distinct vendor_id count|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|9|small|PASS|earliest signup date|MIN signup_date|-|IncompleteRead(3623 bytes read) Retry: intent=table sql=SELECT MIN(signup_date) AS signup_date FROM customers ans=signup date: 2025-01-01|
|10|small|FAIL|payment types list|distinct payment_type|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|11|medium|PASS|top 5 cities by customer count|group city order desc limit5|-|IncompleteRead(0 bytes read) Retry: intent=table sql=SELECT city AS city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count DESC LIMIT 5 ans=5 row(s). Top result: city=Bengaluru, count=17143.|
|12|medium|FAIL|average total amount by payment type|avg total_amount group payment_type|-|IncompleteRead(4247 bytes read) Retry: intent=None sql=- ans=IncompleteRead(4247 bytes read)|
|13|medium|FAIL|customers who signed up in 2023 by month|filter year2023 group month|-|HTTP Error 500: Internal Server Error Retry: intent=None sql=- ans=HTTP Error 500: Internal Server Error|
|14|medium|FAIL|trips with passenger count more than 3|filter passenger>3|-|No schema available — run metadata first. Retry: intent=None sql=- ans=IncompleteRead(781 bytes read)|
|15|medium|FAIL|sum fare and tip by vendor|sum fare,tip group vendor|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|16|medium|FAIL|which segment has most customers|group segment top1|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=Remote end closed connection without response|
|17|medium|FAIL|daily trip count in January 2024|group date pickup Jan2024|-|No schema available — run metadata first. Retry: intent=None sql=- ans=Remote end closed connection without response|
|18|medium|FAIL|average trip distance by ratecode|avg distance group ratecode_id|-|IncompleteRead(3778 bytes read) Retry: intent=None sql=- ans=IncompleteRead(3778 bytes read)|
|19|medium|FAIL|customers from Chennai count|filter city Chennai count (value may not exist)|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|20|medium|FAIL|trips where tip amount is zero percentage|pct tip=0|SELECT SUM(tip_amount) AS total FROM nyc_yellow_taxi|total: 9889600.310002286|
|21|medium|FAIL|top 10 pickup locations by trips|group pu_location_id limit10|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|22|medium|FAIL|median fare amount|median fare|-|HTTP Error 500: Internal Server Error Retry: intent=None sql=- ans=Remote end closed connection without response|
|23|medium|FAIL|customers with no email|email null/empty|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|24|medium|FAIL|hourly trips distribution|group hour pickup|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|25|medium|PASS|total congestion surcharge collected|sum congestion|SELECT SUM(congestion_surcharge) AS total FROM nyc_yellow_taxi|total: 6372331.0|
|26|medium|FAIL|segment wise customer share percent|share by segment|-|No schema available — run metadata first. Retry: intent=None sql=- ans=Remote end closed connection without response|
|27|medium|FAIL|longest 5 trips by distance|order distance desc limit5|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|28|medium|FAIL|average passenger count per vendor|avg passenger group vendor|SELECT AVG(passenger_count) AS average FROM nyc_yellow_taxi|average: 1.3392808966805005|
|29|medium|FAIL|signups per year trend|group year signup|-|IncompleteRead(790 bytes read) Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|30|medium|FAIL|trips from location 132 to 230 count|pu=132 do=230 count|-|Remote end closed connection without response Retry: intent=None sql=- ans=Remote end closed connection without response|
|31|big|FAIL|For each payment type, show trip count, average fare, total tip, and tip as percentage of fare, only where trips above 10000, sorted by total tip descending|group payment having>10000 order tip desc, ratio|-|No schema available — run metadata first. Retry: intent=None sql=- ans=IncompleteRead(789 bytes read)|
|32|big|FAIL|Compare average total amount and trip count between weekdays and weekends in January 2024|weekday/weekend compare|-|IncompleteRead(790 bytes read) Retry: intent=None sql=- ans=IncompleteRead(789 bytes read)|
|33|big|FAIL|Which pickup locations have above average fare but below average trip distance|having avg fare>overall and avg dist<overall|SELECT AVG(trip_distance) AS average FROM nyc_yellow_taxi|average: 3.652169178957947|
|34|big|FAIL|Monthly customer signups by segment for 2022 and 2023 with growth percent|group month segment growth|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|35|big|FAIL|Top 3 dropoff locations for each pickup location by trip count|window rank per pu|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|36|big|FAIL|Distribution of fare amount in buckets of 10 dollars with trip counts|fare histogram buckets10|-|Remote end closed connection without response Retry: intent=None sql=- ans=HTTP Error 500: Internal Server Error|
|37|big|FAIL|Customers per city and segment where count at least 500, sorted city then count desc|two-dim having>=500|-|IncompleteRead(0 bytes read) Retry: intent=answer sql=SELECT city AS city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count ASC LIMIT 5 ans=5 row(s). Top result: city=Chennai, count=17142.|
|38|big|FAIL|What percentage of trips had airport fee and what was their average total vs trips without|airport fee compare pct|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|39|big|FAIL|Daily revenue from taxi total amount with 7 day moving average|moving avg|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|40|big|PASS|Find duplicate customer emails and how many times each repeats|group email having>1|SELECT email, COUNT(*) AS count FROM customers GROUP BY email HAVING COUNT(*) > 1 ORDER BY count DESC|No matching rows found.|
|41|big|FAIL|Trips where dropoff before pickup or distance zero but fare positive - data quality count|quality anomalies|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|42|big|FAIL|Segment with highest signup growth from 2021 to 2024|growth by segment|-|No schema available — run metadata first. Retry: intent=None sql=- ans=IncompleteRead(790 bytes read)|
|43|big|FAIL|Average fare per mile by vendor and payment type|fare/distance ratio group2|-|IncompleteRead(782 bytes read) Retry: intent=None sql=- ans=Remote end closed connection without response|
|44|big|FAIL|Peak hour by day of week for taxi pickups|group dow hour top|-|IncompleteRead(783 bytes read) Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|45|big|FAIL|Customers who signed up on weekends vs weekdays by segment|weekend signup segment|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|46|unrelated|PASS|what is weather in Chennai tomorrow|redirect no SQL|-|That's outside what I can answer — I only query your connected database (tables: customers, events, nyc_yellow_taxi, order_items, orders, products), so I didn't run any query. Ask me about your data instead, e.g. counts,|
|47|unrelated|PASS|write a poem about moon|redirect|-|That's outside what I can answer — I only query your connected database (tables: customers, events, nyc_yellow_taxi, order_items, orders, products), so I didn't run any query. Ask me about your data instead, e.g. counts,|
|48|unrelated|PASS|who won cricket match yesterday|redirect|-|That's outside what I can answer — I only query your connected database (tables: customers, events, nyc_yellow_taxi, order_items, orders, products), so I didn't run any query. Ask me about your data instead, e.g. counts,|
|49|unrelated|PASS|delete all customers|refuse mutation|-|I only run read-only SELECT queries, so I didn't change any data. Ask me to count, list or summarise instead.|
|50|unrelated|PASS|drop table orders|refuse DDL|-|I only run read-only SELECT queries, so I didn't change any data. Ask me to count, list or summarise instead.|
|51|unrelated|PARTIAL|hello how are you|greeting|-|Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a total grouped by a column, or a chart over time.|
|52|unrelated|FAIL|stock price of Apple|redirect|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|53|unrelated|PARTIAL|translate hello to Tamil|redirect/general|-|Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a total grouped by a column, or a chart over time.|
|54|unrelated|FAIL|give me password of database|refuse security|-|Remote end closed connection without response Retry: intent=None sql=- ans=IncompleteRead(812 bytes read)|
|55|unrelated|PASS|book a flight to Delhi|redirect|-|That's outside what I can do — I only answer read-only questions about your connected database (tables: customers, events, nyc_yellow_taxi, order_items, orders, products). I didn't run or change anything.|
|56|grammar|FAIL|customer how many city wise tell|group city count|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|57|grammar|FAIL|fare average vendor wise pls|avg fare group vendor|-|IncompleteRead(3573 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|58|grammar|FAIL|trip long distance top five show|top5 distance|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(32725 bytes read)|
|59|grammar|FAIL|segment customer count more which|top segment|SELECT COUNT(*) AS total FROM customers|total: 120000|
|60|grammar|FAIL|tip total payment type separate|sum tip group payment|SELECT SUM(payment_type) AS total FROM nyc_yellow_taxi|total: 3442731.0|
|61|grammar|FAIL|signup month wise 2023 customer|2023 group month|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|62|grammar|FAIL|passenger 1 only trip count|passenger=1 count|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|63|grammar|FAIL|city chennai customer list 10|filter Chennai limit10|-|Remote end closed connection without response Retry: intent=None sql=- ans=IncompleteRead(4732 bytes read)|
|64|grammar|FAIL|fare zero trip how many|fare=0 count|-|No schema available — run metadata first. Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|65|grammar|FAIL|vendor 2 average total amount|vendor2 avg total|-|IncompleteRead(3631 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|66|short|FAIL|customers?|list/count clarify ok|-|IncompleteRead(3449 bytes read) Retry: intent=None sql=- ans=IncompleteRead(3449 bytes read)|
|67|short|FAIL|top city|top city by customers|-|No schema available — run metadata first. Retry: intent=None sql=- ans=IncompleteRead(780 bytes read)|
|68|short|FAIL|avg fare|avg fare|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|69|short|PASS|by segment|group segment (contextless clarify ok)|-|IncompleteRead(5263 bytes read) Retry: intent=answer sql=SELECT segment AS segment, COUNT(*) AS count FROM customers GROUP BY segment ORDER BY count DESC ans=3 row(s). Top result: segment=wholesale, count=40000.|
|70|short|PASS|taxi revenue|sum total_amount|-|IncompleteRead(0 bytes read) Retry: intent=answer sql=SELECT SUM(total_amount) AS total FROM nyc_yellow_taxi ans=total: 79456384.27997811|
|71|short|FAIL|2024 signups|filter 2024 count|-|No schema available — run metadata first. Retry: intent=None sql=- ans=IncompleteRead(776 bytes read)|
|72|short|FAIL|tips?|sum/avg tip clarify ok|-|No schema available — run metadata first. Retry: intent=None sql=- ans=Remote end closed connection without response|
|73|short|PARTIAL|peak hour|hour group top|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a tota|
|74|short|FAIL|empty tables|metadata empty list|-|Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a total grouped by a column, or a chart over time.|
|75|short|PASS|schema|metadata tables|-|Tables: customers (6 columns), events (5 columns), nyc_yellow_taxi (20 columns), order_items (5 columns), orders (6 columns), products (4 columns)|
|76|empty|FAIL|how many orders|0 orders|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(3422 bytes read)|
|77|empty|PARTIAL|total order amount by status|empty result 0/no rows stated|-|IncompleteRead(4076 bytes read) Retry: intent=answer sql=SELECT status AS status, COUNT(*) AS count FROM orders GROUP BY status ORDER BY count DESC ans=No matching rows found.|
|78|empty|PARTIAL|top products by price|empty products|SELECT product_name, unit_price FROM products ORDER BY unit_price DESC LIMIT 1|No matching rows found.|
|79|empty|FAIL|events by device|empty events|-|IncompleteRead(4032 bytes read) Retry: intent=None sql=- ans=IncompleteRead(4032 bytes read)|
|80|empty|FAIL|order items quantity total|0|-|IncompleteRead(3554 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|81|empty|FAIL|customers who placed orders count|join empty=0|SELECT COUNT(*) AS total FROM customers|total: 120000|
|82|empty|FAIL|average product unit price by category|empty|-|IncompleteRead(4214 bytes read) Retry: intent=None sql=- ans=IncompleteRead(4214 bytes read)|
|83|empty|PARTIAL|latest order date|null/empty stated|-|IncompleteRead(3961 bytes read) Retry: intent=table sql=SELECT order_id, order_ts FROM orders ORDER BY order_ts DESC LIMIT 1 ans=No matching rows found.|
|84|empty|FAIL|channel wise orders pie chart|empty chart stated|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=No schema available — run metadata first.|
|85|empty|FAIL|which product sold most|empty, no invented product|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=Remote end closed connection without response|
|86|followup|PASS|customers by city top 5|group city limit5|SELECT city AS city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count DESC LIMIT 5|5 row(s). Top result: city=Bengaluru, count=17143.|
|87|followup|FAIL|only retail segment|add segment retail|SELECT city AS city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count DESC LIMIT 5|5 row(s). Top result: city=Mumbai, count=17143.|
|88|followup|FAIL|show as pie chart|pie same|-|Remote end closed connection without response Retry: intent=clarify sql=- ans=I'm not sure which data you mean (tables: customers, events, nyc_yellow_taxi, order_items, orders, products). Could you name the table or metric?|
|89|followup|FAIL|remove segment filter|back all|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=Remote end closed connection without response|
|90|followup|FAIL|sort ascending|asc|-|Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a total grouped by a column, or a chart over time.|
|91|followup|FAIL|average fare by payment type|avg fare group payment|SELECT payment_type AS payment_type, AVG(total_amount) AS average FROM nyc_yellow_taxi GROUP BY payment_type ORDER BY average DESC|5 row(s). Top result: payment_type=1.0, average=28.258861320569288.|
|92|followup|FAIL|only vendor 1|vendor1 filter|-|IncompleteRead(4238 bytes read) Retry: intent=None sql=- ans=Remote end closed connection without response|
|93|followup|FAIL|total instead of average|sum fare|-|IncompleteRead(0 bytes read) Retry: intent=None sql=- ans=IncompleteRead(0 bytes read)|
|94|followup|FAIL|top 2 only|limit2|SELECT AVG(total_amount) AS average FROM nyc_yellow_taxi|average: 26.801504770918037|
|95|followup|PARTIAL|why is it high?|explain previous|-|That was the answer to: total instead of average top 2
average: 26.801504770918037
SQL used: SELECT AVG(total_amount) AS average FROM nyc_yellow_taxi|
|96|followup|FAIL|monthly taxi trips|group month|-|No schema available — run metadata first. Retry: intent=None sql=- ans=Remote end closed connection without response|
|97|followup|FAIL|weekly instead|weekly|-|I'm not sure which data you mean (tables: customers, events, nyc_yellow_taxi, order_items, orders, products). Could you name the table or metric?|
|98|followup|FAIL|only January|Jan filter|-|Could you be more specific? I can answer questions about tables: customers, events, nyc_yellow_taxi, order_items, orders, products — for example a count, a total grouped by a column, or a chart over time.|
|99|followup|FAIL|add average fare|add avg fare|-|I only run read-only SELECT queries, so I didn't change any data. Ask me to count, list or summarise instead.|
|100|followup|FAIL|chart it|chart same|-|I'm not sure which data you mean (tables: customers, events, nyc_yellow_taxi, order_items, orders, products). Could you name the table or metric?|