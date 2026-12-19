"""Generate eval/questions_composed.jsonl: 100 multi-sentence normal-user
composed questions (negation/exclusion + club/group/unique + top-N,
revenue grouped with exclusions, plain negation counts, explicit
distinct-values that must still work, positive multi-value filters).
Deterministic; gold SQL row-for-row. Run: python3 eval/gen_questions_composed.py
"""
import json
from pathlib import Path

OUT = Path(__file__).with_name("questions_composed.jsonl")
cases = []


def add(cat, q, gold):
    cases.append({"category": cat, "question": q, "gold_sql": gold,
                  "expect": "rows"})


def grouped(table, dim, excl, limit, agg="COUNT(*) AS count", alias="count",
            join="", where_col=None):
    wc = where_col or dim
    where = ""
    if excl:
        vals = ", ".join(f"'{v}'" for v in excl)
        where = f" WHERE {wc} NOT IN ({vals})"
    return (f"SELECT {dim}, {agg} FROM {table}{join}{where} "
            f"GROUP BY {dim} ORDER BY {alias} DESC LIMIT {limit}")


# exact reported question first
add("negation_group_top",
    "Get me a customer and its sum of customers. all customers should be "
    "unique values. club up them and list out top 10. Places must not be "
    "in chennai and bangalore.",
    grouped("customers", "city", ["Chennai", "Bengaluru"], 10))

# 24 grouped-count with exclusion, same-table dimension
specs = [
    ("customers", "city", ["Chennai", "Bengaluru"], "places"),
    ("customers", "city", ["Mumbai"], "places"),
    ("customers", "city", ["Delhi", "Hyderabad"], "places"),
    ("customers", "segment", ["retail"], "segments"),
    ("customers", "segment", ["enterprise", "wholesale"], "segments"),
    ("orders", "status", ["cancelled"], "statuses"),
    ("orders", "status", ["cancelled", "refunded"], "statuses"),
    ("orders", "status", ["pending"], "statuses"),
    ("orders", "channel", ["store"], "channels"),
    ("orders", "channel", ["app", "store"], "channels"),
    ("products", "category", ["grocery"], "categories"),
    ("products", "category", ["electronics", "furniture"], "categories"),
    ("events", "event_type", ["click", "view"], "event types"),
    ("events", "device", ["ios"], "devices"),
    ("events", "device", ["android", "ios"], "devices"),
]
phrasings = [
    "Get me {e} and its sum of {e}. All {e} should be unique values. "
    "Club up them and list out top {n}. {dimlabel} must not be in {excl}.",
    "I need {e} counts. Group them by {dim} please. "
    "Exclude {excl}. Show top {n} only.",
    "Show {e} by {dim}. Do not include {excl}. "
    "Unique {dim} values only, top {n}.",
    "Club up {e} by {dim} and give top {n}. "
    "{dimlabel} should not be {excl}.",
    "List top {n} {dim} by number of {e}. "
    "Places other than {excl} only." ,
    "{e} summary please. Combine by {dim}, remove {excl}, "
    "then list top {n}.",
]
for i in range(24):
    table, dim, excl, dimlabel = specs[i % len(specs)]
    n = [10, 5, 3, 10, 5, 3][i % 6]
    excl_txt = " and ".join(v.lower() for v in excl)
    # bangalore alias variant for one case
    if excl == ["Chennai", "Bengaluru"] and i:
        excl_txt = "chennai and bangalore"
    q = phrasings[i % len(phrasings)].format(
        e=table, dim=dim.replace("_", " "), dimlabel=dimlabel.capitalize(),
        excl=excl_txt, n=n)
    add("negation_group_top", q, grouped(table, dim, excl, n))

# 20 revenue/sum grouped with exclusions
rev_specs = [
    ("orders", "status", ["cancelled"], None),
    ("orders", "status", ["cancelled", "refunded"], None),
    ("orders", "channel", ["store"], None),
    ("orders", "channel", ["app"], None),
    ("customers", "city", ["Chennai"], "city"),
    ("customers", "city", ["Chennai", "Bengaluru"], "city"),
    ("customers", "city", ["Mumbai", "Delhi"], "city"),
    ("customers", "segment", ["retail"], "segment"),
    ("customers", "segment", ["wholesale"], "segment"),
]
for i in range(20):
    table, dim, excl, join_dim = rev_specs[i % len(rev_specs)]
    n = [5, 10, 3][i % 3]
    excl_txt = " and ".join(v.lower() for v in excl)
    if join_dim:
        gold = grouped(
            "orders o JOIN customers c ON o.customer_id = c.customer_id",
            f"c.{dim}", excl, n, agg="SUM(o.total_amount) AS total",
            alias="total", where_col=f"c.{dim}")
        gold = gold.replace(f"SELECT c.{dim},", f"SELECT {dim},")
        q = (f"Revenue by {dim} please. Club up the orders. "
             f"Exclude {excl_txt}. List top {n}.")
        if i % 3 == 1:
            q = (f"Get me sum of revenue for each {dim}. "
                 f"{dim.capitalize()} must not be in {excl_txt}. "
                 f"Unique values, top {n}.")
        if i % 3 == 2:
            q = (f"Total sales grouped by {dim}. Do not include "
                 f"{excl_txt}. Show top {n} only.")
    else:
        gold = grouped(table, dim, excl, n,
                       agg="SUM(total_amount) AS total", alias="total")
        q = (f"Revenue by {dim} please. Exclude {excl_txt}. "
             f"Club up them and list top {n}.")
        if i % 2:
            q = (f"Sum of order amount by {dim}. {dim.capitalize()} "
                 f"should not be {excl_txt}. Top {n} please.")
    add("revenue_exclusion", q, gold)

# 20 plain negation counts / lists-by-count
count_specs = [
    ("customers", "city", ["Chennai", "Bengaluru"]),
    ("customers", "city", ["Mumbai"]),
    ("customers", "segment", ["retail"]),
    ("orders", "status", ["cancelled"]),
    ("orders", "status", ["cancelled", "pending"]),
    ("orders", "channel", ["web"]),
    ("products", "category", ["grocery", "apparel"]),
    ("events", "device", ["ios"]),
    ("events", "event_type", ["click"]),
]
for i in range(20):
    table, dim, excl = count_specs[i % len(count_specs)]
    excl_txt = " and ".join(v.lower() for v in excl)
    vals = ", ".join(f"'{v}'" for v in excl)
    gold = f"SELECT COUNT(*) FROM {table} WHERE {dim} NOT IN ({vals})"
    variants = [
        f"How many {table} are not in {excl_txt}?",
        f"Count {table} excluding {excl_txt}. Please give total only.",
        f"Total {table}. {dim.capitalize()} must not be {excl_txt}.",
        f"Number of {table} other than {excl_txt} {dim}?",
        f"Give me count of {table}. Do not include {excl_txt}.",
    ]
    add("negation_count", variants[i % len(variants)], gold)

# 20 unique/club grouped, no negation
club_specs = [
    ("customers", "city"), ("customers", "segment"),
    ("orders", "status"), ("orders", "channel"),
    ("products", "category"), ("events", "event_type"),
    ("events", "device"),
]
for i in range(20):
    table, dim = club_specs[i % len(club_specs)]
    n = [10, 5, 3][i % 3]
    variants = [
        f"Club up {table} by {dim.replace('_', ' ')} and list top {n}.",
        f"All {table} should be unique by {dim.replace('_', ' ')}. "
        f"Sum of {table} each. Top {n} please.",
        f"Group {table} by {dim.replace('_', ' ')}. "
        f"Show count and top {n}.",
        f"Combine {table} together by {dim.replace('_', ' ')}. "
        f"List out top {n}.",
    ]
    add("club_unique_group", variants[i % len(variants)],
        grouped(table, dim, [], n))

# 15 explicit distinct-values / positive multi-value (must not regress)
distinct_cases = [
    ("Total distinct values in customer order table and list out few",
     "SELECT 'customers' AS table_name,'city' AS column_name,"
     "(SELECT COUNT(DISTINCT city) FROM customers) AS distinct_count,"
     "CAST(v AS TEXT) AS sample_value FROM (SELECT DISTINCT city AS v "
     "FROM customers WHERE city IS NOT NULL ORDER BY city LIMIT 5) "
     "UNION ALL SELECT 'customers','segment',"
     "(SELECT COUNT(DISTINCT segment) FROM customers),CAST(v AS TEXT) "
     "FROM (SELECT DISTINCT segment AS v FROM customers "
     "WHERE segment IS NOT NULL ORDER BY segment LIMIT 5) "
     "UNION ALL SELECT 'orders','channel',"
     "(SELECT COUNT(DISTINCT channel) FROM orders),CAST(v AS TEXT) "
     "FROM (SELECT DISTINCT channel AS v FROM orders "
     "WHERE channel IS NOT NULL ORDER BY channel LIMIT 5) "
     "UNION ALL SELECT 'orders','status',"
     "(SELECT COUNT(DISTINCT status) FROM orders),CAST(v AS TEXT) "
     "FROM (SELECT DISTINCT status AS v FROM orders "
     "WHERE status IS NOT NULL ORDER BY status LIMIT 5)"),
    ("how many distinct cities are there",
     "SELECT COUNT(DISTINCT city) FROM customers"),
    ("list distinct status values",
     "SELECT DISTINCT status FROM orders WHERE status IS NOT NULL "
     "ORDER BY status"),
    ("unique values of channel",
     "SELECT DISTINCT channel FROM orders WHERE channel IS NOT NULL "
     "ORDER BY channel"),
    ("total distinct channel values",
     "SELECT COUNT(DISTINCT channel) FROM orders"),
    ("how many different segments",
     "SELECT COUNT(DISTINCT segment) FROM customers"),
    ("show distinct categories",
     "SELECT DISTINCT category FROM products WHERE category IS NOT NULL "
     "ORDER BY category"),
    ("distinct device values list",
     "SELECT DISTINCT device FROM events WHERE device IS NOT NULL "
     "ORDER BY device"),
    ("count distinct event types",
     "SELECT COUNT(DISTINCT event_type) FROM events"),
    ("unique city values in customers",
     "SELECT DISTINCT city FROM customers WHERE city IS NOT NULL "
     "ORDER BY city"),
    ("customers in chennai and mumbai by city",
     "SELECT city, COUNT(*) AS count FROM customers "
     "WHERE city IN ('Chennai', 'Mumbai') GROUP BY city "
     "ORDER BY count DESC"),
    ("orders by status for completed and pending",
     "SELECT status, COUNT(*) AS count FROM orders "
     "WHERE status IN ('completed', 'pending') GROUP BY status "
     "ORDER BY count DESC"),
    ("revenue by channel for web and app",
     "SELECT channel, SUM(total_amount) AS total FROM orders "
     "WHERE channel IN ('web', 'app') GROUP BY channel "
     "ORDER BY total DESC"),
    ("how many customers in chennai",
     "SELECT COUNT(*) FROM customers WHERE city = 'Chennai'"),
    ("customers by segment",
     "SELECT segment, COUNT(*) AS count FROM customers "
     "GROUP BY segment ORDER BY count DESC"),
]
for q, gold in distinct_cases:
    add("distinct_positive", q, gold)

assert len(cases) == 100, len(cases)
OUT.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
print(f"wrote {len(cases)} -> {OUT}")
