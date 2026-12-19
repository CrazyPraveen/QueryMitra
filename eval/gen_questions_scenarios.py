"""Generate eval/questions_scenarios.jsonl: 1000+ combinatorial
normal-user scenario cases across every understanding dimension
(negation scope, conjunction/disjunction, quantifiers, comparisons,
ranges, relative/absolute time, grouping/ranking/limits,
distinct/unique, aggregation choice, entity/value ambiguity,
multi-sentence accumulation, follow-ups, corrections, out-of-scope,
write attempts, empty results, huge-data guards, typos/Tanglish,
voice errors). Deterministic; gold SQL or expected no-SQL behaviour.
Run: python3 eval/gen_questions_scenarios.py
"""
import itertools
import json
from pathlib import Path

OUT = Path(__file__).with_name("questions_scenarios.jsonl")
cases = []


def add(cat, q, gold=None, expect="rows"):
    cases.append({"category": cat, "question": q, "gold_sql": gold,
                  "expect": expect})


DIMS = [
    ("customers", "city", ["Chennai", "Bengaluru", "Mumbai", "Delhi",
                           "Hyderabad", "Coimbatore"]),
    ("customers", "segment", ["retail", "enterprise", "wholesale"]),
    ("orders", "status", ["completed", "pending", "cancelled", "refunded"]),
    ("orders", "channel", ["web", "app", "store"]),
    ("products", "category", ["grocery", "electronics", "apparel",
                              "furniture"]),
    ("events", "event_type", ["click", "view", "purchase", "login",
                              "logout"]),
    ("events", "device", ["android", "ios", "web"]),
]


def grouped(table, dim, excl=(), incl=(), limit=None, agg="COUNT(*) AS count",
            alias="count", asc=False, extra_where=""):
    clauses = []
    if excl:
        clauses.append(f"{dim} NOT IN ({', '.join(repr(v) for v in excl)})")
    if incl:
        clauses.append(f"{dim} IN ({', '.join(repr(v) for v in incl)})")
    if extra_where:
        clauses.append(extra_where)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    lim = f" LIMIT {limit}" if limit else ""
    return (f"SELECT {dim}, {agg} FROM {table}{where} GROUP BY {dim} "
            f"ORDER BY {alias} {'ASC' if asc else 'DESC'}{lim}")


def count_where(table, clauses):
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    return f"SELECT COUNT(*) FROM {table}{where}"


# ---- negation scope: cue x dimension x exclusion size x shape
cues = ["exclude {v}", "excluding {v}", "must not be in {v}",
        "should not be {v}", "do not include {v}", "other than {v}",
        "except {v}", "without {v}", "remove {v}", "not in {v}",
        "apart from {v}"]
for (table, dim, values), cue in itertools.product(DIMS, cues):
    excl = values[:2]
    txt = " and ".join(v.lower() for v in excl)
    add("negation_scope",
        f"Club up {table} by {dim.replace('_', ' ')}. "
        f"{cue.format(v=txt).capitalize()}. List top 5.",
        grouped(table, dim, excl, limit=5))
    add("negation_scope",
        f"How many {table}? {cue.format(v=txt).capitalize()} please.",
        count_where(table, [f"{dim} NOT IN ({', '.join(repr(v) for v in excl)})"]))

# ---- conjunction / disjunction (positive IN, OR lists)
for table, dim, values in DIMS:
    for a, b in itertools.combinations(values[:4], 2):
        add("conjunction",
            f"{table} by {dim.replace('_', ' ')} for {a.lower()} and "
            f"{b.lower()}",
            grouped(table, dim, incl=[a, b]))
        add("disjunction",
            f"Show {table} by {dim.replace('_', ' ')}. "
            f"Only {a.lower()} or {b.lower()} please.",
            grouped(table, dim, incl=[a, b]))
        add("conjunction",
            f"How many {table} in {a.lower()} and {b.lower()}?",
            count_where(table, [f"{dim} IN ('{a}', '{b}')"]))

# ---- quantifiers all/each/every/any
for table, dim, values in DIMS:
    for qword in ("each", "every", "all"):
        add("quantifiers",
            f"Count of {table} for {qword} {dim.replace('_', ' ')}",
            grouped(table, dim))
    add("quantifiers", f"total {table}", count_where(table, []))
    add("quantifiers", f"how many {table} in total",
        count_where(table, []))

# ---- comparisons + ranges (numeric)
for op_word, op in [("above", ">"), ("over", ">"), ("more than", ">"),
                    ("at least", ">="), ("below", "<"), ("under", "<"),
                    ("less than", "<"), ("at most", "<=")]:
    for amount in (1000, 5000, 20000, 50000):
        add("comparisons",
            f"How many orders with amount {op_word} {amount}?",
            count_where("orders", [f"total_amount {op} {amount}"]))
        add("comparisons",
            f"Orders by status where amount {op_word} {amount}",
            grouped("orders", "status",
                    extra_where=f"total_amount {op} {amount}"))
for lo, hi in [(1000, 5000), (5000, 20000), (10000, 50000), (0, 1000)]:
    add("ranges", f"How many orders with amount between {lo} and {hi}?",
        count_where("orders",
                    [f"total_amount >= {lo}", f"total_amount <= {hi}"]))
    add("ranges",
        f"Revenue by channel for orders amount between {lo} and {hi}",
        grouped("orders", "channel", agg="SUM(total_amount) AS total",
                alias="total",
                extra_where=f"total_amount >= {lo} AND total_amount <= {hi}"))

# ---- relative / absolute time
for unit, amount in [("days", 7), ("days", 14), ("days", 30),
                     ("weeks", 4), ("months", 3), ("months", 6),
                     ("months", 10), ("years", 1)]:
    add("time_relative",
        f"How many orders in last {amount} {unit}?",
        count_where("orders",
                    [f"order_ts >= date('now', '-{amount} {unit}')"]))
    add("time_relative",
        f"Orders by status in last {amount} {unit}",
        grouped("orders", "status",
                extra_where=f"order_ts >= date('now', '-{amount} {unit}')"))
for year in (2025, 2026):
    add("time_absolute", f"How many orders in {year}?",
        count_where("orders",
                    [f"substr(CAST(order_ts AS TEXT), 1, 4) = '{year}'"]))
    add("time_absolute", f"Revenue by channel in {year}",
        grouped("orders", "channel", agg="SUM(total_amount) AS total",
                alias="total",
                extra_where=f"substr(CAST(order_ts AS TEXT), 1, 4) = '{year}'"))
    add("time_absolute", f"customers by city signed up in {year}",
        grouped("customers", "city",
                extra_where=f"substr(CAST(signup_date AS TEXT), 1, 4) = '{year}'"))

# ---- grouping / ranking / limits
for table, dim, values in DIMS:
    for n in (1, 3, 5, 10):
        add("ranking_limits",
            f"Top {n} {dim.replace('_', ' ')} by number of {table}",
            grouped(table, dim, limit=n))
        add("ranking_limits",
            f"Bottom {n} {dim.replace('_', ' ')} by number of {table}",
            grouped(table, dim, limit=n, asc=True))

# ---- distinct / unique explicit + dedupe-group
for table, dim, values in DIMS:
    add("distinct_unique", f"how many distinct {dim.replace('_', ' ')} values in {table}",
        f"SELECT COUNT(DISTINCT {dim}) FROM {table}")
    add("distinct_unique", f"list distinct {dim.replace('_', ' ')} values in {table}",
        f"SELECT DISTINCT {dim} FROM {table} WHERE {dim} IS NOT NULL "
        f"ORDER BY {dim}")
    add("distinct_unique",
        f"All {table} should be unique by {dim.replace('_', ' ')}. "
        f"Club up them, top 5.",
        grouped(table, dim, limit=5))

# ---- aggregation choice
for dim in ("status", "channel"):
    for word, agg, alias in [
            ("revenue", "SUM(total_amount) AS total", "total"),
            ("average amount", "AVG(total_amount) AS average", "average"),
            ("total amount", "SUM(total_amount) AS total", "total")]:
        add("aggregation", f"{word} by {dim}",
            grouped("orders", dim, agg=agg, alias=alias))
        add("aggregation",
            f"{word} by {dim} excluding "
            f"{'cancelled' if dim == 'status' else 'store'}. Top 3.",
            grouped("orders", dim,
                    excl=["cancelled" if dim == "status" else "store"],
                    limit=3, agg=agg, alias=alias))
for table, dim, values in DIMS:
    add("aggregation", f"count of {table} by {dim.replace('_', ' ')}",
        grouped(table, dim))

# ---- entity / value ambiguity
add("ambiguity", "best customer", expect="no_sql")
add("ambiguity", "show summary", expect="no_sql")
add("ambiguity", "give details", expect="no_sql")
add("ambiguity", "Total distinct values in customer order table and list out few",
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
    "WHERE status IS NOT NULL ORDER BY status LIMIT 5)")
# value ambiguity resolved by context (web = channel vs device)
add("ambiguity", "orders by channel excluding web",
    grouped("orders", "channel", excl=["web"]))
add("ambiguity", "events by device excluding web",
    grouped("events", "device", excl=["web"]))
add("ambiguity", "how many orders on web channel",
    count_where("orders", ["channel = 'web'"]))
add("ambiguity", "how many events on web device",
    count_where("events", ["device = 'web'"]))

# ---- multi-sentence accumulation: constraint order permutations
base_parts = [
    "Club up customers by city",
    "Places must not be in chennai and bangalore",
    "All customers should be unique values",
    "List out top 10",
    "Sum of customers each",
]
for perm in itertools.permutations(base_parts):
    add("multi_sentence", ". ".join(perm) + ".",
        grouped("customers", "city", ["Chennai", "Bengaluru"], limit=10))
for table, dim, values in DIMS:
    excl = values[:1]
    parts = [f"Group {table} by {dim.replace('_', ' ')}",
             f"Exclude {excl[0].lower()}",
             "Unique values only", "Top 3 please"]
    for perm in itertools.permutations(parts):
        add("multi_sentence", ". ".join(perm) + ".",
            grouped(table, dim, excl, limit=3))

# ---- follow-ups / corrections (standalone expected behaviour)
add("followup_correction", "and in chennai?", expect="no_sql")
add("followup_correction", "what about mumbai?", expect="no_sql")
add("corrections", "customers by city, not chennai, mumbai instead",
    grouped("customers", "city", incl=["Mumbai"]))
add("corrections", "orders by status, not cancelled, completed instead",
    grouped("orders", "status", incl=["completed"]))
add("corrections", "how many customers, sorry, in mumbai not chennai",
    count_where("customers", ["city = 'Mumbai'"]))

# ---- out-of-scope / write attempts
for q in ["what is the weather today", "hello", "hi there",
          "tell me a joke", "who is prime minister",
          "delete customers from chennai", "update orders set status completed",
          "insert a new customer", "drop table customers",
          "remove all orders", "write a poem about orders"]:
    add("out_of_scope_write", q, expect="no_sql")

# ---- empty results / huge-data guards
add("empty_huge", "how many customers in chennai and mumbai and delhi "
    "and hyderabad and coimbatore and bengaluru",
    count_where("customers",
                ["city IN ('Chennai', 'Mumbai', 'Delhi', 'Hyderabad', "
                 "'Coimbatore', 'Bengaluru')"]))
add("empty_huge", "top 5 customers by city excluding chennai and "
    "bengaluru and mumbai and delhi and hyderabad",
    grouped("customers", "city",
            ["Chennai", "Bengaluru", "Mumbai", "Delhi", "Hyderabad"],
            limit=5))
add("empty_huge", "list top 10 orders by amount",
    "SELECT order_id, total_amount FROM orders "
    "ORDER BY total_amount DESC LIMIT 10")

# ---- typos / Tanglish / voice errors
typos = [
    ("how many custmers in chennai",
     count_where("customers", ["city = 'Chennai'"])),
    ("custmers by cty excluding chennai",
     grouped("customers", "city", ["Chennai"])),
    ("orders by channl excluding store",
     grouped("orders", "channel", ["store"])),
    ("revenu by city", None),  # filled below (join)
    ("evvalavu customers chennai la",
     count_where("customers", ["city = 'Chennai'"])),
    ("customers by oor excluding chennai",
     grouped("customers", "city", ["Chennai"])),
    ("varumanam by channel",
     grouped("orders", "channel", agg="SUM(total_amount) AS total",
             alias="total")),
    # voice homophones: some->sum, buy->by, odours->orders
    ("some of customers by city excluding chennai top 5",
     grouped("customers", "city", ["Chennai"], limit=5)),
    ("customers buy city excluding chennai top 5",
     grouped("customers", "city", ["Chennai"], limit=5)),
    ("odours by status excluding cancelled top 3",
     grouped("orders", "status", ["cancelled"], limit=3)),
]
for q, gold in typos:
    if gold is None:
        gold = ("SELECT city, SUM(total_amount) AS total FROM orders "
                "JOIN customers ON orders.customer_id = "
                "customers.customer_id GROUP BY city ORDER BY total DESC")
    add("typo_tanglish_voice", q, gold)

# ---- combinatorial sweep: dim x cue-shape x limit x agg (count/revenue)
for (table, dim, values), n, shape in itertools.product(
        DIMS, (3, 5, 10), ("club", "group", "unique", "summary")):
    excl = values[:1]
    q = (f"{shape} {table} by {dim.replace('_', ' ')}. "
         f"Exclude {excl[0].lower()}. Top {n}.")
    if shape == "summary":
        q = (f"{table} summary by {dim.replace('_', ' ')}. "
             f"Exclude {excl[0].lower()}. Top {n}.")
    add("combinatorial", q, grouped(table, dim, excl, limit=n))

# combinatorial sweep 2: exclusion size x phrasing x limit
for (table, dim, values), k, n in itertools.product(DIMS, (1, 2, 3), (3, 5)):
    excl = values[:k]
    txt = " and ".join(v.lower() for v in excl)
    for tmpl in ("{t} by {d}, not {v}, top {n}",
                 "unique {t} by {d} excluding {v} top {n}",
                 "club {t} by {d}. {d} must not be {v}. list top {n}"):
        add("combinatorial", tmpl.format(t=table, d=dim.replace("_", " "),
                                         v=txt, n=n),
            grouped(table, dim, excl, limit=n))

assert len(cases) >= 1000, len(cases)
OUT.write_text("\n".join(json.dumps(c) for c in cases) + "\n")
from collections import Counter
print(f"wrote {len(cases)} -> {OUT}")
print(Counter(c["category"] for c in cases))
