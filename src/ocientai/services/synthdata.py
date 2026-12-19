"""Synthetic text-to-SQL dataset generator (Phase 1 specialised model).

Template families are parameterised by *profiled* values from the sample DB
(distinct values, numeric/date ranges), paraphrased, wrapped in the four
output intents, then execution-filtered: only SQL that runs read-only and
returns sane results survives. Output is the exact chat-format SFT JSONL
that training/train_qlora.py consumes, plus synthetic DPO hard negatives
(wrong column / SELECT * / missing TimeKey filter) and dataset stats.

No LLM, no GPU, no extra deps — deterministic for a given seed, so the
dataset is reproducible and diff-able in git.
"""
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ocientai.adapters.llm_common import SYSTEM_PROMPT
from ocientai.domain.catalog import Catalog, Column, GlossaryTerm, Join, Table
from ocientai.services import retrieval
from ocientai.services.guardrails import validate_sql
from ocientai.core.logging_setup import get_logger
from ocientai.services.pipeline import generate_glossary

log = get_logger('synthdata')

# Ocient teaching annotations for the sample schema: order_ts/event_ts act as
# the TimeKey, customer_id as the Clustering Key (see MODEL_PLAN.md).
TIME_KEYS = {"orders": "order_ts", "events": "event_ts"}
CLUSTERING_KEYS = {"orders": ["customer_id"], "events": ["customer_id"]}
JOINS = [Join("orders", "customer_id", "customers", "customer_id", "declared"),
         Join("order_items", "order_id", "orders", "order_id", "declared"),
         Join("order_items", "product_id", "products", "product_id", "declared"),
         Join("events", "customer_id", "customers", "customer_id", "inferred")]


@dataclass
class Example:
    question: str
    intent: str                      # sql_only | answer | chart | table | clarify
    sql: str | None
    explanation: str
    family: str
    difficulty: str = "easy"         # easy | medium | hard
    chart: dict | None = None
    assumptions: list = field(default_factory=list)
    tags: list = field(default_factory=list)

    def assistant_json(self) -> str:
        return json.dumps({"intent": self.intent, "sql": self.sql,
                           "explanation": self.explanation,
                           "assumptions": self.assumptions, "chart": self.chart,
                           "confidence": 0.95 if self.sql else 0.4})


# ---------------------------------------------------------------- profiling
def build_catalog(db_path: str) -> Catalog:
    """Introspect the sample DB + profiling values into a Catalog."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    catalog = Catalog(database=Path(db_path).stem, adapter="sqlite")
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    for name in names:
        table = Table(name=name, time_key=TIME_KEYS.get(name, ""),
                      clustering_key=CLUSTERING_KEYS.get(name, []),
                      row_count=conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        for _, col_name, col_type, _, _, pk in conn.execute(f"PRAGMA table_info({name})"):
            col = Column(name=col_name, data_type=col_type or "TEXT",
                         is_primary_key=bool(pk))
            distinct = conn.execute(
                f"SELECT COUNT(DISTINCT {col_name}) FROM {name}").fetchone()[0]
            col.distinct_count = distinct
            if distinct <= 20 and "email" not in col_name and "name" not in col_name:
                col.distinct_values = [r[0] for r in conn.execute(
                    f"SELECT DISTINCT {col_name} FROM {name} WHERE {col_name} IS NOT NULL "
                    f"ORDER BY 1 LIMIT 20")]
            lo, hi = conn.execute(
                f"SELECT MIN({col_name}), MAX({col_name}) FROM {name}").fetchone()
            col.min_value, col.max_value = lo, hi
            table.columns.append(col)
        catalog.tables.append(table)
    conn.close()
    catalog.joins = [j for j in JOINS
                     if catalog.table(j.left_table) and catalog.table(j.right_table)]
    return catalog


def _values(catalog: Catalog, table: str, column: str) -> list:
    tbl = catalog.table(table)
    col = tbl.column(column) if tbl else None
    return list(col.distinct_values) if col else []


# ---------------------------------------------------------------- templates
def _q(text: str) -> str:
    return text[0].upper() + text[1:] + ("?" if not text.endswith("?") else "")


@dataclass(frozen=True)
class _ProfileValues:
    """Profiled distinct values the template families parameterise over."""
    cities: list
    segments: list
    statuses: list
    channels: list
    categories: list
    event_types: list
    devices: list


# (question, sql, family, difficulty, tags, chart, intent, explanation) -> None
_AddFn = Callable[..., None]


def _make_add(ex: list[Example]) -> _AddFn:
    def add(question: str, sql: str | None, family: str,
            difficulty: str = "easy", tags: Iterable[str] = (),
            chart: dict | None = None, intent: str | None = None,
            explanation: str = "") -> None:
        # Intent wrappers are applied later; default from shape.
        ex.append(Example(question=question, intent=intent or "answer", sql=sql,
                          explanation=explanation or f"Answers: {question}",
                          family=family, difficulty=difficulty,
                          chart=chart, tags=list(tags)))
    return add


def _candidates_counts(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    cities = vals.cities
    segments = vals.segments
    statuses = vals.statuses
    channels = vals.channels
    categories = vals.categories
    event_types = vals.event_types
    # --- counts & filters (answer) ---
    for city in cities:
        add(f"how many customers are in {city}",
            f"SELECT COUNT(*) AS customers FROM customers WHERE city = '{city}'",
            "count_filter", tags=["filter", "value_grounding"])
        add(f"how many {city} customers signed up in 2025",
            f"SELECT COUNT(*) AS customers FROM customers WHERE city = '{city}' "
            "AND signup_date >= '2025-01-01' AND signup_date < '2026-01-01'",
            "count_filter_date", "medium", ["filter", "date_range"])
    for seg in segments:
        add(f"how many {seg} customers do we have",
            f"SELECT COUNT(*) AS customers FROM customers WHERE segment = '{seg}'",
            "count_filter", tags=["filter", "value_grounding"])
    for status in statuses:
        add(f"how many orders are {status}",
            f"SELECT COUNT(*) AS orders FROM orders WHERE status = '{status}'",
            "count_filter", tags=["filter", "value_grounding"])
    for ch in channels:
        add(f"how many orders came through the {ch} channel",
            f"SELECT COUNT(*) AS orders FROM orders WHERE channel = '{ch}'",
            "count_filter", tags=["filter", "value_grounding", "synonym"])
    for cat in categories:
        add(f"how many products are in the {cat} category",
            f"SELECT COUNT(*) AS products FROM products WHERE category = '{cat}'",
            "count_filter", tags=["filter", "value_grounding"])
    for ev in event_types:
        add(f"how many {ev} events were recorded",
            f"SELECT COUNT(*) AS events FROM events WHERE event_type = '{ev}'",
            "count_filter", tags=["filter", "value_grounding"])


def _candidates_aggregates(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    statuses = vals.statuses
    cities = vals.cities
    # --- aggregates (answer / table / chart shapes) ---
    groupings = [
        ("customers by city", "SELECT city, COUNT(*) AS customers FROM customers "
         "GROUP BY city ORDER BY customers DESC"),
        ("customers by segment", "SELECT segment, COUNT(*) AS customers FROM customers "
         "GROUP BY segment ORDER BY customers DESC"),
        ("orders by status", "SELECT status, COUNT(*) AS orders FROM orders "
         "GROUP BY status ORDER BY orders DESC"),
        ("orders by channel", "SELECT channel, COUNT(*) AS orders FROM orders "
         "GROUP BY channel ORDER BY orders DESC"),
        ("revenue by status", "SELECT status, ROUND(SUM(total_amount), 2) AS revenue "
         "FROM orders GROUP BY status ORDER BY revenue DESC"),
        ("revenue by channel", "SELECT channel, ROUND(SUM(total_amount), 2) AS revenue "
         "FROM orders GROUP BY channel ORDER BY revenue DESC"),
        ("average order value by channel",
         "SELECT channel, ROUND(AVG(total_amount), 2) AS avg_order_value FROM orders "
         "GROUP BY channel ORDER BY avg_order_value DESC"),
        ("products by category", "SELECT category, COUNT(*) AS products FROM products "
         "GROUP BY category ORDER BY products DESC"),
        ("average product price by category",
         "SELECT category, ROUND(AVG(unit_price), 2) AS avg_price FROM products "
         "GROUP BY category ORDER BY avg_price DESC"),
        ("events by type", "SELECT event_type, COUNT(*) AS events FROM events "
         "GROUP BY event_type ORDER BY events DESC"),
        ("events by device", "SELECT device, COUNT(*) AS events FROM events "
         "GROUP BY device ORDER BY events DESC"),
    ]
    for label, sql in groupings:
        add(label, sql, "group_by", tags=["aggregate", "group_by"],
            chart={"chart_type": "bar", "x": sql.split()[1].rstrip(","),
                   "y": "value", "title": label.title()})
    for status in statuses:
        add(f"total revenue from {status} orders",
            f"SELECT ROUND(SUM(total_amount), 2) AS revenue FROM orders "
            f"WHERE status = '{status}'", "aggregate_filter",
            tags=["aggregate", "filter", "glossary_metric"])
    for city in cities:
        add(f"average order value for customers in {city}",
            "SELECT ROUND(AVG(o.total_amount), 2) AS avg_order_value FROM orders o "
            f"JOIN customers c ON o.customer_id = c.customer_id WHERE c.city = '{city}'",
            "join_aggregate_filter", "medium", ["join", "aggregate", "filter"])
    add("what is the total revenue", "SELECT ROUND(SUM(total_amount), 2) AS revenue FROM orders",
        "aggregate", tags=["aggregate", "glossary_metric"])
    add("what is the average order value",
        "SELECT ROUND(AVG(total_amount), 2) AS avg_order_value FROM orders",
        "aggregate", tags=["aggregate"])
    add("what is the most expensive product price",
        "SELECT MAX(unit_price) AS max_price FROM products", "aggregate",
        tags=["aggregate"])
    add("how many distinct customers have placed an order",
        "SELECT COUNT(DISTINCT customer_id) AS customers FROM orders",
        "distinct_count", "medium", ["distinct"])


def _candidates_joins(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    cities = vals.cities
    categories = vals.categories
    segments = vals.segments
    # --- joins (2 and 3 tables) ---
    join_groupings = [
        ("revenue by city", "SELECT c.city, ROUND(SUM(o.total_amount), 2) AS revenue "
         "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
         "GROUP BY c.city ORDER BY revenue DESC"),
        ("orders by city", "SELECT c.city, COUNT(*) AS orders FROM orders o "
         "JOIN customers c ON o.customer_id = c.customer_id "
         "GROUP BY c.city ORDER BY orders DESC"),
        ("revenue by customer segment",
         "SELECT c.segment, ROUND(SUM(o.total_amount), 2) AS revenue FROM orders o "
         "JOIN customers c ON o.customer_id = c.customer_id "
         "GROUP BY c.segment ORDER BY revenue DESC"),
        ("units sold by product category",
         "SELECT p.category, SUM(oi.quantity) AS units FROM order_items oi "
         "JOIN products p ON oi.product_id = p.product_id "
         "GROUP BY p.category ORDER BY units DESC"),
        ("revenue by product category",
         "SELECT p.category, ROUND(SUM(oi.line_amount), 2) AS revenue "
         "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
         "GROUP BY p.category ORDER BY revenue DESC"),
        ("events by customer city",
         "SELECT c.city, COUNT(*) AS events FROM events e "
         "JOIN customers c ON e.customer_id = c.customer_id "
         "GROUP BY c.city ORDER BY events DESC"),
    ]
    for label, sql in join_groupings:
        add(label, sql, "join_group_by", "medium", ["join", "aggregate", "group_by"],
            chart={"chart_type": "bar", "x": label.split()[-1], "y": "value",
                   "title": label.title()})
    for n in (5, 10, 20):
        add(f"top {n} customers by revenue",
            "SELECT c.customer_name, ROUND(SUM(o.total_amount), 2) AS revenue "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            f"GROUP BY c.customer_name ORDER BY revenue DESC LIMIT {n}",
            "top_n_join", "medium", ["join", "top_n", "limit"])
        add(f"top {n} products by units sold",
            "SELECT p.product_name, SUM(oi.quantity) AS units FROM order_items oi "
            "JOIN products p ON oi.product_id = p.product_id "
            f"GROUP BY p.product_name ORDER BY units DESC LIMIT {n}",
            "top_n_join", "medium", ["join", "top_n", "limit"])
    for city in cities:
        add(f"top 5 customers by revenue in {city}",
            "SELECT c.customer_name, ROUND(SUM(o.total_amount), 2) AS revenue "
            "FROM orders o JOIN customers c ON o.customer_id = c.customer_id "
            f"WHERE c.city = '{city}' GROUP BY c.customer_name "
            "ORDER BY revenue DESC LIMIT 5",
            "top_n_join_filter", "hard", ["join", "top_n", "filter"])
    # 3-table joins
    for cat in categories:
        add(f"revenue from {cat} products by channel",
            "SELECT o.channel, ROUND(SUM(oi.line_amount), 2) AS revenue "
            "FROM order_items oi JOIN orders o ON oi.order_id = o.order_id "
            "JOIN products p ON oi.product_id = p.product_id "
            f"WHERE p.category = '{cat}' GROUP BY o.channel ORDER BY revenue DESC",
            "join3_group_by", "hard", ["join3", "aggregate", "filter"])
    for seg in segments:
        add(f"units sold to {seg} customers by category",
            "SELECT p.category, SUM(oi.quantity) AS units FROM order_items oi "
            "JOIN orders o ON oi.order_id = o.order_id "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "JOIN products p ON oi.product_id = p.product_id "
            f"WHERE c.segment = '{seg}' GROUP BY p.category ORDER BY units DESC",
            "join4_group_by", "hard", ["join3", "aggregate", "filter"])


def _candidates_time(add: _AddFn, vals: _ProfileValues, ex: list[Example], rng: random.Random) -> None:
    event_types = vals.event_types
    # --- time / TimeKey-aware (Ocient-style) ---
    for month in range(1, 13):
        add(f"how many orders were placed in 2026-{month:02d}",
            f"SELECT COUNT(*) AS orders FROM orders WHERE order_ts >= '2026-{month:02d}-01' "
            f"AND order_ts < '2026-{month % 12 + 1:02d}-01'"
            if month < 12 else
            "SELECT COUNT(*) AS orders FROM orders WHERE order_ts >= '2026-12-01' "
            "AND order_ts < '2027-01-01'",
            "timekey_range", "medium", ["ocient_timekey", "date_range"],
            explanation="Filters on the order_ts TimeKey so Ocient prunes segments.")
    add("monthly order trend in 2026",
        "SELECT substr(order_ts, 1, 7) AS month, COUNT(*) AS orders FROM orders "
        "WHERE order_ts >= '2026-01-01' AND order_ts < '2027-01-01' "
        "GROUP BY month ORDER BY month", "time_bucket", "medium",
        ["ocient_timekey", "trend"],
        chart={"chart_type": "line", "x": "month", "y": "orders",
               "title": "Monthly orders"})
    add("monthly revenue trend in 2026",
        "SELECT substr(order_ts, 1, 7) AS month, ROUND(SUM(total_amount), 2) AS revenue "
        "FROM orders WHERE order_ts >= '2026-01-01' AND order_ts < '2027-01-01' "
        "GROUP BY month ORDER BY month", "time_bucket", "medium",
        ["ocient_timekey", "trend", "glossary_metric"],
        chart={"chart_type": "line", "x": "month", "y": "revenue",
               "title": "Monthly revenue"})
    add("daily events in December 2026",
        "SELECT substr(event_ts, 1, 10) AS day, COUNT(*) AS events FROM events "
        "WHERE event_ts >= '2026-12-01' AND event_ts < '2027-01-01' "
        "GROUP BY day ORDER BY day", "time_bucket", "medium",
        ["ocient_timekey", "trend"],
        chart={"chart_type": "line", "x": "day", "y": "events", "title": "Daily events"})
    # TimeKey + Clustering Key together (the Ocient fast path)
    for cid in rng.sample(range(1, 201), 12):
        add(f"orders by customer {cid} in the second half of 2026",
            "SELECT order_id, order_ts, status, total_amount FROM orders "
            f"WHERE customer_id = {cid} AND order_ts >= '2026-07-01' "
            "AND order_ts < '2027-01-01' ORDER BY order_ts LIMIT 100",
            "timekey_clustering", "medium",
            ["ocient_timekey", "ocient_clustering", "filter"],
            explanation="Filters on Clustering Key customer_id and TimeKey order_ts.")
        add(f"total spent by customer {cid} in 2026",
            "SELECT ROUND(SUM(total_amount), 2) AS revenue FROM orders "
            f"WHERE customer_id = {cid} AND order_ts >= '2026-01-01' "
            "AND order_ts < '2027-01-01'",
            "timekey_clustering", "medium",
            ["ocient_timekey", "ocient_clustering", "aggregate"])
    for ev in event_types:
        add(f"{ev} events by device in December 2026",
            "SELECT device, COUNT(*) AS events FROM events "
            f"WHERE event_type = '{ev}' AND event_ts >= '2026-12-01' "
            "AND event_ts < '2027-01-01' GROUP BY device ORDER BY events DESC",
            "timekey_group_by", "medium", ["ocient_timekey", "group_by", "filter"])


def _candidates_harder(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    statuses = vals.statuses
    channels = vals.channels
    cities = vals.cities
    segments = vals.segments
    # --- harder SQL shapes ---
    add("customers who have never placed an order",
        "SELECT c.customer_id, c.customer_name, c.city FROM customers c "
        "LEFT JOIN orders o ON o.customer_id = c.customer_id "
        "WHERE o.order_id IS NULL LIMIT 100", "anti_join", "hard", ["join", "null"])
    add("cities with more than 30 customers",
        "SELECT city, COUNT(*) AS customers FROM customers GROUP BY city "
        "HAVING COUNT(*) > 30 ORDER BY customers DESC", "having", "medium",
        ["group_by", "having"])
    add("channels with average order value above 50000",
        "SELECT channel, ROUND(AVG(total_amount), 2) AS avg_order_value FROM orders "
        "GROUP BY channel HAVING AVG(total_amount) > 50000 "
        "ORDER BY avg_order_value DESC", "having", "medium", ["group_by", "having"])
    add("share of orders by status as a percentage",
        "SELECT status, COUNT(*) AS orders, "
        "ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct "
        "FROM orders GROUP BY status ORDER BY orders DESC", "window", "hard",
        ["window", "aggregate"])
    add("customers whose total spend is above the average customer spend",
        "WITH spend AS (SELECT customer_id, SUM(total_amount) AS total FROM orders "
        "GROUP BY customer_id) SELECT customer_id, ROUND(total, 2) AS total_spend "
        "FROM spend WHERE total > (SELECT AVG(total) FROM spend) "
        "ORDER BY total_spend DESC LIMIT 50", "cte_subquery", "hard",
        ["cte", "subquery", "aggregate"])
    add("order value bands: how many orders are small, medium and large",
        "SELECT CASE WHEN total_amount < 10000 THEN 'small' "
        "WHEN total_amount < 50000 THEN 'medium' ELSE 'large' END AS band, "
        "COUNT(*) AS orders FROM orders GROUP BY band ORDER BY orders DESC",
        "case_when", "hard", ["case", "group_by"])
    for status in statuses:
        for ch in channels:
            add(f"revenue from {status} orders on the {ch} channel",
                "SELECT ROUND(SUM(total_amount), 2) AS revenue FROM orders "
                f"WHERE status = '{status}' AND channel = '{ch}'",
                "aggregate_filter2", "medium", ["aggregate", "filter", "glossary_metric"])
    for city in cities:
        for seg in segments:
            add(f"how many {seg} customers are in {city}",
                "SELECT COUNT(*) AS customers FROM customers "
                f"WHERE city = '{city}' AND segment = '{seg}'",
                "count_filter2", tags=["filter", "value_grounding"])
    for lo, hi in [(1000, 10000), (10000, 50000), (50000, 100000)]:
        add(f"how many orders are between {lo} and {hi} in value",
            f"SELECT COUNT(*) AS orders FROM orders WHERE total_amount >= {lo} "
            f"AND total_amount < {hi}", "range_filter", "medium",
            ["filter", "range"])
    add("which cities have customers", "SELECT DISTINCT city FROM customers ORDER BY city",
        "distinct_list", tags=["distinct"])
    add("list the product categories", "SELECT DISTINCT category FROM products ORDER BY category",
        "distinct_list", tags=["distinct"])


def _candidates_hard_negatives(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    # --- hard negatives: ambiguous / unanswerable -> clarify, never guess ---
    for question, why in [
        ("show me the best customers", "Best by revenue, orders, or recency?"),
        ("how are sales doing", "Which metric and time period?"),
        ("revenue by region", "There is no region column; city is available."),
        ("orders by salesperson", "There is no salesperson column in the schema."),
        ("customer satisfaction by city", "No satisfaction data in the schema."),
        ("profit by category", "Cost data is absent, so profit cannot be computed."),
        ("top products", "Top by units, revenue, or price — and how many?"),
        ("recent orders", "How recent, and which columns?"),
    ]:
        ex.append(Example(question=question, intent="clarify", sql=None,
                          explanation=why, family="hard_negative_clarify",
                          difficulty="hard", tags=["hard_negative", "clarify"],
                          assumptions=[why]))


def _candidates_paraphrases(add: _AddFn, vals: _ProfileValues, ex: list[Example]) -> None:
    # --- paraphrase variants (glossary synonyms teach wording robustness) ---
    swaps = [("revenue", "sales"), ("customers", "clients"), ("orders", "purchases"),
             ("how many", "count of"), ("total", "overall")]
    variants = []
    for cand in list(ex):
        if cand.intent == "clarify":
            continue
        for old, new in swaps:
            if old in cand.question:
                variants.append(Example(
                    question=cand.question.replace(old, new, 1), intent=cand.intent,
                    sql=cand.sql, explanation=cand.explanation, family=cand.family,
                    difficulty=cand.difficulty, chart=cand.chart,
                    assumptions=cand.assumptions, tags=cand.tags + ["paraphrase"]))
                break
    ex.extend(variants)



def _candidates_scenarios_generic(add: _AddFn, catalog: Catalog) -> None:
    """Scenario-matrix families parameterised by ANY catalog: negation
    scope, club/unique grouping, top/bottom ranking, quantifiers,
    comparisons/ranges, corrections, distinct-positive. No table or
    column names are assumed — dimensions/values come from profiling,
    so a hospital/education DB generates its own training data."""
    def esc(v):
        return str(v).replace("'", "''")
    for table in catalog.tables:
        numeric = [c for c in table.columns
                   if any(k in (c.data_type or "").upper()
                          for k in ("INT", "REAL", "NUM", "DEC", "FLOAT"))
                   and not c.name.endswith("_id")
                   and not c.is_primary_key]
        for col in table.columns:
            vals = [v for v in (col.distinct_values or [])
                    if isinstance(v, str) and v]
            if not (2 <= len(vals) <= 20) or col.is_primary_key:
                continue
            dim = col.name.replace("_", " ")
            ent = table.name.replace("_", " ")
            a, b = vals[0], vals[1]
            grouped = (f"SELECT {col.name}, COUNT(*) AS count FROM "
                       f"{table.name} WHERE {col.name} NOT IN "
                       f"('{esc(a)}', '{esc(b)}') GROUP BY {col.name} "
                       f"ORDER BY count DESC LIMIT 10")
            add(f"Get me {ent} and its sum of {ent}. All {ent} should be "
                f"unique values. Club up them by {dim} and list out "
                f"top 10. {dim} must not be in {a} and {b}.",
                grouped, "scenario_negation_group_top", "hard",
                ("negation", "group", "top", "unique"))
            add(f"{ent} by {dim} excluding {a}. Top 5.",
                f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
                f"WHERE {col.name} NOT IN ('{esc(a)}') "
                f"GROUP BY {col.name} ORDER BY count DESC LIMIT 5",
                "scenario_negation_group_top", "medium",
                ("negation", "group", "top"))
            add(f"Count of {ent} for every {dim}",
                f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
                f"GROUP BY {col.name} ORDER BY count DESC",
                "scenario_quantifier", "easy", ("quantifier", "group"))
            add(f"Bottom 3 {dim} by number of {ent}",
                f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
                f"GROUP BY {col.name} ORDER BY count ASC LIMIT 3",
                "scenario_ranking", "medium", ("ranking", "bottom"))
            add(f"Distinct values of {dim} in {ent} with count and "
                f"list few samples",
                f"SELECT {col.name} AS value, COUNT(*) AS distinct_count "
                f"FROM {table.name} GROUP BY {col.name} "
                f"ORDER BY distinct_count DESC",
                "scenario_distinct", "medium", ("distinct",))
            add(f"{ent} by {dim}, not {a}, {b} instead",
                f"SELECT {col.name}, COUNT(*) AS count FROM {table.name} "
                f"WHERE {col.name} = '{esc(b)}' GROUP BY {col.name}",
                "scenario_correction", "hard", ("correction",))
            if numeric:
                m = numeric[0]
                add(f"How many {ent} with {m.name.replace('_', ' ')} "
                    f"between 100 and 10000?",
                    f"SELECT COUNT(*) AS total FROM {table.name} WHERE "
                    f"{m.name} >= 100 AND {m.name} <= 10000",
                    "scenario_range", "medium", ("range", "comparison"))
                add(f"Average {m.name.replace('_', ' ')} by {dim} "
                    f"excluding {a}. Top 3.",
                    f"SELECT {col.name}, AVG({m.name}) AS average FROM "
                    f"{table.name} WHERE {col.name} NOT IN ('{esc(a)}') "
                    f"GROUP BY {col.name} ORDER BY average DESC LIMIT 3",
                    "scenario_aggregation", "medium",
                    ("avg", "negation", "top"))


def generate_candidates(catalog: Catalog, rng: random.Random) -> list[Example]:
    """All template families, parameterised by profiled values."""
    vals = _ProfileValues(
        cities=_values(catalog, "customers", "city"),
        segments=_values(catalog, "customers", "segment"),
        statuses=_values(catalog, "orders", "status"),
        channels=_values(catalog, "orders", "channel"),
        categories=_values(catalog, "products", "category"),
        event_types=_values(catalog, "events", "event_type"),
        devices=_values(catalog, "events", "device"))
    ex: list[Example] = []
    add = _make_add(ex)
    if not {"customers", "orders", "products", "events"} <= \
            set(catalog.tables if isinstance(catalog.tables, dict)
                else [t.name for t in catalog.tables]):
        # non-sample schema: generic scenario families only
        _candidates_scenarios_generic(add, catalog)
        return ex
    _candidates_counts(add, vals, ex)
    _candidates_aggregates(add, vals, ex)
    _candidates_joins(add, vals, ex)
    _candidates_time(add, vals, ex, rng)
    _candidates_harder(add, vals, ex)
    _candidates_hard_negatives(add, vals, ex)
    _candidates_paraphrases(add, vals, ex)
    _candidates_scenarios_generic(add, catalog)
    return ex


# ---------------------------------------------------------------- intents
WRAPPERS = {
    "sql_only": ["give me SQL for {}", "write a query for {}", "SQL only: {}"],
    "answer": ["{}", "tell me {}", "what is the answer for {}"],
    "chart": ["chart {}", "plot {}", "show a graph of {}"],
    "table": ["show a table of {}", "list {}", "tabulate {}"],
}


def apply_intents(candidates: list[Example], rng: random.Random) -> list[Example]:
    """Expand each candidate into intent variants the shape supports.

    Scalar results -> answer/sql_only. Grouped results -> all four intents.
    Clarify examples stay clarify. This teaches intent routing, not just SQL.
    """
    out: list[Example] = []
    for cand in candidates:
        if cand.intent == "clarify":
            out.append(cand)
            continue
        grouped = bool(re.search(r"GROUP BY|DISTINCT|LIMIT", cand.sql or "", re.I))
        intents = ["answer", "sql_only", "chart", "table"] if grouped \
            else ["answer", "sql_only"]
        for intent in intents:
            wrapper = rng.choice(WRAPPERS[intent])
            question = _q(wrapper.format(cand.question)) \
                if "{}" in wrapper and not wrapper.startswith("{}") else _q(cand.question)
            chart = cand.chart if intent == "chart" else None
            if intent == "chart" and chart is None:
                chart = {"chart_type": "bar", "x": "label", "y": "value",
                         "title": cand.question.title()}
            out.append(Example(question=question, intent=intent, sql=cand.sql,
                               explanation=cand.explanation, family=cand.family,
                               difficulty=cand.difficulty, chart=chart,
                               assumptions=cand.assumptions, tags=cand.tags))
    return out


# ------------------------------------------------------- execution filtering
def execution_filter(examples: list[Example], db_path: str,
                     max_rows: int = 1000) -> tuple[list[Example], dict]:
    """Keep only examples whose SQL runs read-only with sane results."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.set_progress_handler(lambda: 1 if _deadline_hit() else 0, 100_000)
    kept, reasons = [], Counter()
    seen: set[str] = set()
    for ex in examples:
        key = hashlib.sha1(f"{ex.intent}|{ex.question.lower()}|{ex.sql}".encode()).hexdigest()
        if key in seen:
            reasons["duplicate"] += 1
            continue
        seen.add(key)
        if ex.intent == "clarify":
            if ex.sql is not None:
                reasons["clarify_with_sql"] += 1
                continue
            kept.append(ex)
            continue
        try:
            sql = validate_sql(ex.sql or "")
        except ValueError as exc:
            log.debug("guardrail rejected %r: %s", ex.sql, exc)
            reasons["guardrail_reject"] += 1
            continue
        _arm_deadline()
        try:
            rows = conn.execute(sql).fetchmany(max_rows + 1)
        except sqlite3.Error as exc:
            log.debug("execution failed %r: %s", sql, exc)
            reasons["execution_error"] += 1
            continue
        if not rows:
            reasons["empty_result"] += 1
            continue
        if len(rows) > max_rows:
            reasons["too_many_rows"] += 1
            continue
        if all(v is None for row in rows for v in row):
            reasons["all_null"] += 1
            continue
        if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] is None:
            reasons["null_scalar"] += 1
            continue
        if ex.intent == "chart" and (len(rows) < 2 or len(rows[0]) < 2
                                     or not isinstance(rows[0][1], (int, float))):
            reasons["chart_shape"] += 1
            continue
        kept.append(ex)
    conn.close()
    return kept, {"candidates": len(examples), "kept": len(kept),
                  "rejected": dict(reasons)}


_DEADLINE = [0.0]


def _arm_deadline(seconds: float = 2.0) -> None:
    import time
    _DEADLINE[0] = time.monotonic() + seconds


def _deadline_hit() -> bool:
    import time
    return time.monotonic() > _DEADLINE[0]


# ------------------------------------------------------------------- output
def to_sft_row(ex: Example, catalog: Catalog, glossary: list[GlossaryTerm]) -> dict:
    """Chat-format row identical in shape to finetune.export_sft_dataset,
    but with the full INTENT+SCHEMA+QUESTION prompt the chat engine sends."""
    used = [t for t in catalog.tables
            if ex.sql and re.search(rf"\b{t.name}\b", ex.sql, re.I)] or catalog.tables
    prompt = "\n\n".join([f"INTENT: {ex.intent}",
                          "SCHEMA:\n" + retrieval.schema_prompt(used, catalog, glossary),
                          f"QUESTION: {ex.question}"])
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": ex.assistant_json()}],
            "_meta": {"family": ex.family, "difficulty": ex.difficulty,
                      "intent": ex.intent, "tags": ex.tags, "source": "synthetic"}}


def hard_negative_dpo(examples: list[Example], catalog: Catalog,
                      glossary: list[GlossaryTerm], limit: int = 200) -> list[dict]:
    """Synthetic preference pairs: correct SQL vs a plausible wrong variant."""
    pairs = []
    for ex in examples:
        if not ex.sql or len(pairs) >= limit:
            continue
        wrong = None
        if "NOT IN" in ex.sql:            # inverted negation (the bug)
            wrong = ex.sql.replace("NOT IN", "IN")
        elif "order_ts >=" in ex.sql:      # drop the TimeKey filter (Ocient anti-pattern)
            wrong = re.sub(r"\s*AND order_ts >= '[^']+'( AND order_ts < '[^']+')?",
                           "", ex.sql)
            wrong = re.sub(r"WHERE order_ts >= '[^']+' AND ", "WHERE ", wrong)
        elif "SUM(total_amount)" in ex.sql:   # wrong aggregate column
            wrong = ex.sql.replace("SUM(total_amount)", "SUM(customer_id)")
        elif "GROUP BY" in ex.sql:            # SELECT * instead of the aggregate
            wrong = "SELECT * FROM " + re.search(r"FROM (\w+)", ex.sql).group(1)
        if not wrong or wrong == ex.sql:
            continue
        row = to_sft_row(ex, catalog, glossary)
        rejected = Example(ex.question, ex.intent, wrong, ex.explanation, ex.family)
        pairs.append({"prompt": row["messages"][:2],
                      "chosen": [row["messages"][2]],
                      "rejected": [{"role": "assistant",
                                    "content": rejected.assistant_json()}],
                      "_meta": {"source": "synthetic_hard_negative",
                                "family": ex.family}})
    return pairs


def split_dataset(examples: list[Example], seed: int = 42,
                  val_ratio: float = 0.1) -> tuple[list[Example], list[Example]]:
    """Stratified (intent+family) deterministic train/val split."""
    rng = random.Random(seed)
    groups: dict[str, list[Example]] = {}
    for ex in examples:
        groups.setdefault(f"{ex.intent}|{ex.family}", []).append(ex)
    train, val = [], []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda e: e.question)
        rng.shuffle(rows)
        cut = max(1, round(len(rows) * val_ratio)) if len(rows) >= 5 else 0
        val.extend(rows[:cut])
        train.extend(rows[cut:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def dataset_stats(examples: list[Example], rows: list[dict]) -> dict:
    chars = sum(len(json.dumps(r)) for r in rows)
    return {"rows": len(examples), "approx_tokens": chars // 4,
            "by_intent": dict(Counter(e.intent for e in examples)),
            "by_family": dict(Counter(e.family for e in examples)),
            "by_difficulty": dict(Counter(e.difficulty for e in examples)),
            "by_tag": dict(Counter(t for e in examples for t in e.tags)),
            "unique_questions": len({e.question.lower() for e in examples}),
            "unique_sql": len({e.sql for e in examples if e.sql})}


def generate_dataset(db_path: str, out_dir: str = "training/data",
                     seed: int = 42) -> dict:
    """End-to-end: profile -> generate -> intent-expand -> execution-filter
    -> split -> write train/val/DPO JSONL + stats.json. Returns stats."""
    rng = random.Random(seed)
    catalog = build_catalog(db_path)
    glossary = generate_glossary(catalog)
    candidates = apply_intents(generate_candidates(catalog, rng), rng)
    kept, filter_stats = execution_filter(candidates, db_path)
    train, val = split_dataset(kept, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, rows_ex in (("synth_train", train), ("synth_val", val)):
        rows = [to_sft_row(e, catalog, glossary) for e in rows_ex]
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        written[name] = {"path": str(path), **dataset_stats(rows_ex, rows)}
    dpo = hard_negative_dpo(train, catalog, glossary)
    (out / "synth_dpo.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in dpo))
    stats = {"seed": seed, "execution_filter": filter_stats,
             "glossary_terms": len(glossary), "tables": len(catalog.tables),
             "train": written["synth_train"], "val": written["synth_val"],
             "dpo_pairs": len(dpo)}
    (out / "synth_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
