"""Combinatorial generator for eval/questions_understanding.jsonl.

100 NEW paraphrased/composed questions built from slots (operation x
dimension x filter x time x wording wrapper, plus typos/Tanglish and
unwanted paraphrases) — not copies of existing eval patterns. Gold SQL
is written from the slot semantics, independently of the parser.
"""
import itertools
import json
from pathlib import Path

OUT = Path(__file__).with_name("questions_understanding.jsonl")
cases = []


def add(category, question, gold_sql=None):
    cases.append({"category": category, "question": question,
                  "gold_sql": gold_sql,
                  "expect": "no_sql" if gold_sql is None else "rows"})


# exact reported failure first
add("time",
    "Show histogram for orders placed last 10 months in interval of week bases",
    "SELECT date(order_ts,'weekday 0','-6 days') AS bucket, COUNT(*) AS count "
    "FROM orders WHERE order_ts >= date('now','-10 months') "
    "GROUP BY bucket ORDER BY bucket")

# grouped counts/revenue, paraphrase wrappers x dimensions
wrappers = ["{agg} by {dim}", "please give me {agg} split by {dim}",
            "what is the {agg} for each {dim}?",
            "{agg} across {dim} please"]
dims = [("channel", "orders", "channel"), ("status", "orders", "status"),
        ("city", "customers", "city"), ("segment", "customers", "segment"),
        ("category", "products", "category"), ("device", "events", "device")]
for i, ((dim, table, col), wrapper) in enumerate(
        itertools.product(dims, wrappers)):
    if i >= 20:
        break
    if table == "orders" and i % 2:
        add("grouped", wrapper.format(agg="revenue", dim=dim),
            f"SELECT {col}, SUM(total_amount) AS total FROM orders "
            f"GROUP BY {col}")
    else:
        entity = {"orders": "orders", "customers": "customers",
                  "products": "products", "events": "events"}[table]
        add("grouped", wrapper.format(agg=f"how many {entity}", dim=dim),
            f"SELECT {col}, COUNT(*) AS count FROM {table} GROUP BY {col}")

# cross-table grouped (dimension on joined table)
for dim, gold in [
    ("city", "SELECT c.city, SUM(o.total_amount) AS total FROM orders o "
             "JOIN customers c ON c.customer_id=o.customer_id GROUP BY c.city"),
    ("segment", "SELECT c.segment, SUM(o.total_amount) AS total FROM orders o "
                "JOIN customers c ON c.customer_id=o.customer_id "
                "GROUP BY c.segment"),
]:
    for wrapper in ("total sales per {dim}", "revenue grouped by {dim} please",
                    "earnings across {dim}"):
        add("grouped", wrapper.format(dim=dim), gold)

# filters: value x operation wording
for value, col, table in [("Chennai", "city", "customers"),
                          ("Mumbai", "city", "customers"),
                          ("enterprise", "segment", "customers"),
                          ("retail", "segment", "customers"),
                          ("completed", "status", "orders"),
                          ("cancelled", "status", "orders"),
                          ("app", "channel", "orders"),
                          ("web", "channel", "orders")]:
    if table == "customers":
        add("filter", f"how many customers are from {value}?"
            if col == "city" else f"count of {value} customers",
            f"SELECT COUNT(*) AS total FROM customers WHERE {col}='{value}'")
    else:
        add("filter", f"total revenue from {value} orders"
            if col == "status" else f"revenue for {value} channel orders",
            f"SELECT SUM(total_amount) AS total FROM orders "
            f"WHERE {col}='{value}'")

# time granularity x range (histogram/trend phrasings)
time_cases = [
    ("weekly orders in the last 6 months", "week", 6, "months", "COUNT(*)"),
    ("orders per week over past 12 weeks", "week", 12, "weeks", "COUNT(*)"),
    ("daily order count last 30 days", "day", 30, "days", "COUNT(*)"),
    ("monthly revenue last 8 months", "month", 8, "months",
     "SUM(total_amount)"),
    ("revenue by month in the last 1 years", "month", 1, "years",
     "SUM(total_amount)"),
    ("histogram of orders by week last 4 months", "week", 4, "months",
     "COUNT(*)"),
    ("order count each month past 5 months", "month", 5, "months",
     "COUNT(*)"),
    ("weekly revenue trend last 10 weeks", "week", 10, "weeks",
     "SUM(total_amount)"),
    ("orders grouped by day in last 14 days", "day", 14, "days", "COUNT(*)"),
    ("show monthly orders for last 9 months", "month", 9, "months",
     "COUNT(*)"),
]
bucket = {"day": "substr(CAST(order_ts AS TEXT),1,10)",
          "week": "date(order_ts,'weekday 0','-6 days')",
          "month": "substr(CAST(order_ts AS TEXT),1,7)"}
for question, gran, amount, unit, agg in time_cases:
    alias = "total" if "SUM" in agg else "count"
    add("time", question,
        f"SELECT {bucket[gran]} AS bucket, {agg} AS {alias} FROM orders "
        f"WHERE order_ts >= date('now','-{amount} {unit}') "
        f"GROUP BY bucket ORDER BY bucket")

# aggregates / averages paraphrases
for question, gold in [
    ("what is the average order amount?",
     "SELECT AVG(total_amount) AS average FROM orders"),
    ("mean unit price of products",
     "SELECT AVG(unit_price) AS average FROM products"),
    ("average revenue per channel",
     "SELECT channel, AVG(total_amount) AS average FROM orders "
     "GROUP BY channel"),
    ("total amount of all orders",
     "SELECT SUM(total_amount) AS total FROM orders"),
    ("how much revenue did we make?",
     "SELECT SUM(total_amount) AS total FROM orders"),
    ("sum of quantity by category",
     "SELECT p.category, SUM(i.quantity) AS total FROM order_items i "
     "JOIN products p ON p.product_id=i.product_id GROUP BY p.category"),
]:
    add("aggregate", question, gold)

# top-N paraphrases
for question, gold in [
    ("top 3 customers by spending",
     "SELECT c.customer_name, SUM(o.total_amount) AS total FROM customers c "
     "JOIN orders o ON o.customer_id=c.customer_id "
     "GROUP BY c.customer_name ORDER BY total DESC LIMIT 3"),
    ("top 5 products by revenue",
     "SELECT p.product_name, SUM(i.line_amount) AS total FROM products p "
     "JOIN order_items i ON i.product_id=p.product_id "
     "GROUP BY p.product_name ORDER BY total DESC LIMIT 5"),
    ("highest 4 cities by revenue",
     "SELECT c.city, SUM(o.total_amount) AS total FROM orders o "
     "JOIN customers c ON c.customer_id=o.customer_id GROUP BY c.city "
     "ORDER BY total DESC LIMIT 4"),
    ("top 5 channel by order count",
     "SELECT channel, COUNT(*) AS count FROM orders GROUP BY channel "
     "ORDER BY count DESC LIMIT 5"),
]:
    add("topn", question, gold)

# typos + Tanglish
for question, gold in [
    ("how many custmers from chennai",
     "SELECT COUNT(*) AS total FROM customers WHERE city='Chennai'"),
    ("revenu by chanel",
     "SELECT channel, SUM(total_amount) AS total FROM orders GROUP BY channel"),
    ("ordrs by status",
     "SELECT status, COUNT(*) AS count FROM orders GROUP BY status"),
    ("evvalavu customers by city",
     "SELECT city, COUNT(*) AS count FROM customers GROUP BY city"),
    ("varumanam by segment",
     "SELECT c.segment, SUM(o.total_amount) AS total FROM orders o "
     "JOIN customers c ON c.customer_id=o.customer_id GROUP BY c.segment"),
    ("histogrm for orders last 3 months weekly",
     "SELECT date(order_ts,'weekday 0','-6 days') AS bucket, COUNT(*) AS count "
     "FROM orders WHERE order_ts >= date('now','-3 months') "
     "GROUP BY bucket ORDER BY bucket"),
    ("averge order amount by status",
     "SELECT status, AVG(total_amount) AS average FROM orders GROUP BY status"),
    ("top 5 custmers by revenue",
     "SELECT c.customer_name, SUM(o.total_amount) AS total FROM customers c "
     "JOIN orders o ON o.customer_id=c.customer_id "
     "GROUP BY c.customer_name ORDER BY total DESC LIMIT 5"),
]:
    add("typo_tanglish", question, gold)

# composed: filter + dimension, filter + time, dimension + time
for question, gold in [
    ("revenue by channel for completed orders",
     "SELECT channel, SUM(total_amount) AS total FROM orders "
     "WHERE status='completed' GROUP BY channel"),
    ("how many completed orders by channel",
     "SELECT channel, COUNT(*) AS count FROM orders "
     "WHERE status='completed' GROUP BY channel"),
    ("monthly completed order revenue last 6 months",
     "SELECT substr(CAST(order_ts AS TEXT),1,7) AS period, "
     "SUM(total_amount) AS total FROM orders WHERE status='completed' "
     "AND order_ts >= date('now','-6 months') GROUP BY period"),
    ("weekly app orders last 8 weeks",
     "SELECT date(order_ts,'weekday 0','-6 days') AS bucket, COUNT(*) AS count "
     "FROM orders WHERE channel='app' "
     "AND order_ts >= date('now','-8 weeks') GROUP BY bucket"),
    ("customers by segment in Chennai",
     "SELECT segment, COUNT(*) AS count FROM customers "
     "WHERE city='Chennai' GROUP BY segment"),
    ("orders by status in 2026",
     "SELECT status, COUNT(*) AS count FROM orders "
     "WHERE substr(CAST(order_ts AS TEXT),1,4)='2026' GROUP BY status"),
    ("revenue by city for enterprise customers",
     "SELECT c.city, SUM(o.total_amount) AS total FROM orders o "
     "JOIN customers c ON c.customer_id=o.customer_id "
     "WHERE c.segment='enterprise' GROUP BY c.city"),
    ("average order amount by channel for completed orders",
     "SELECT channel, AVG(total_amount) AS average FROM orders "
     "WHERE status='completed' GROUP BY channel"),
]:
    add("composed", question, gold)

# unwanted paraphrases (must not query)
for question in [
    "will it rain in Chennai tomorrow?",
    "tell me a joke about customers",
    "who is the prime minister?",
    "write a poem about orders",
    "what is the capital of France?",
    "should I buy stocks today?",
    "hello there friend",
    "explain quantum physics simply",
    "what movies released this week?",
    "how do I cook biryani?",
    "translate hello to French",
    "what is your favourite colour?",
]:
    add("unwanted", question)

# pad grouped paraphrases to exactly 100 with new slot combos
extra_dims = [("status", "orders"), ("channel", "orders"),
              ("city", "customers"), ("segment", "customers"),
              ("device", "events"), ("category", "products")]
i = 0
while len(cases) < 100:
    dim, table = extra_dims[i % len(extra_dims)]
    wrappers2 = ["count of {t} per {d}", "how many {t} for each {d}",
                 "{t} count across {d}", "number of {t} by {d} please"]
    add("grouped", wrappers2[i % len(wrappers2)].format(t=table, d=dim),
        f"SELECT {dim}, COUNT(*) AS count FROM {table} GROUP BY {dim}")
    i += 1

assert len(cases) == 100, len(cases)
OUT.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
print(f"wrote {len(cases)} cases to {OUT}")
