#!/usr/bin/env python3
"""Generate the universal vocabulary bank into config/understanding.toml.

Curated generic language categories (never schema/business names):
request, count, sum, avg, min, max, median, percentile, variance,
mode, ranking, sort, ties, filter, include, exclude, negation,
boolean, nulls, duplicates, uniqueness, time, granularity,
comparison, text_search, relationships, join_types, grouping, cohort,
segmentation, ratios, growth, statistics, data_quality, metadata,
sql_dev, performance, ops, security, data_engineering, output,
tamil, tanglish, hindi, hinglish. Variants are generated
(please/show-me prefixes, plural/verb forms) and deduplicated.
Idempotent: replaces the marked [vocabulary_bank] section.
"""
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CURATED = {
    "request": ["show", "give me", "get me", "list", "fetch", "display",
                "tell me", "find", "bring", "pull", "i want", "need",
                "can you show", "please show", "kaattu", "dikhao",
                "batao", "chahiye"],
    "count": ["count", "how many", "number of", "total number",
              "evvalavu", "ethanai", "kitne", "kitna", "ginati"],
    "sum": ["sum", "total", "add up", "club up", "combined total",
            "motham", "jod", "kul jod", "some of"],
    "avg": ["average", "avg", "mean", "per head", "sarasari", "ausat"],
    "min": ["minimum", "min", "lowest", "smallest", "least", "kammi",
            "sabse kam"],
    "max": ["maximum", "max", "highest", "largest", "biggest", "most",
            "adhigam", "sabse zyada"],
    "median": ["median", "middle value", "nadhu madhippu"],
    "percentile": ["percentile", "p50", "p90", "p95", "p99",
                   "quartile", "decile"],
    "variance": ["variance", "standard deviation", "stddev", "spread",
                 "variability"],
    "mode": ["mode", "most frequent", "most common", "frequent"],
    "ranking": ["top", "bottom", "rank", "ranking", "best", "worst",
                "first", "last", "leaderboard"],
    "sort": ["sort", "order by", "ascending", "descending", "asc",
             "desc", "arrange", "varisai"],
    "ties": ["ties", "tied", "same rank", "joint", "equal rank"],
    "filter": ["where", "only", "filter", "for", "with", "having",
               "mattum", "sirf"],
    "include": ["include", "including", "with", "serthu", "shamil"],
    "exclude": ["exclude", "excluding", "except", "other than",
                "without", "remove", "illaama", "thavira", "chhodkar",
                "bina"],
    "negation": ["not", "no", "never", "must not", "should not",
                 "do not include", "is not", "are not", "nahi",
                 "mat", "illa"],
    "boolean": ["and", "or", "both", "either", "any", "all", "every",
                "each", "aur", "ya", "matrum", "alladhu"],
    "nulls": ["null", "nulls", "missing", "empty", "blank", "no value",
              "kaali", "khali"],
    "duplicates": ["duplicate", "duplicates", "repeated", "same again",
                   "dohra"],
    "uniqueness": ["unique", "distinct", "different", "dedupe",
                   "no duplicates", "thanithuvam", "alag"],
    "time": ["today", "yesterday", "last week", "last month",
             "this month", "this year", "recent", "latest", "indha",
             "maadham", "aaj", "kal", "mahina", "saal"],
    "granularity": ["daily", "weekly", "monthly", "quarterly",
                    "yearly", "per day", "per week", "per month",
                    "bucket", "interval"],
    "comparison": ["above", "below", "over", "under", "more than",
                   "less than", "at least", "at most", "between",
                   "greater", "smaller", "compare", "versus", "vs"],
    "text_search": ["contains", "starts with", "ends with", "like",
                    "matching", "search", "find text", "keyword"],
    "relationships": ["related", "belongs to", "linked", "connected",
                      "per customer", "per order"],
    "join_types": ["inner join", "left join", "right join",
                   "full join", "cross join", "anti join",
                   "semi join", "self join"],
    "grouping": ["group by", "grouped by", "club up", "combine",
                 "merge", "roll up", "aggregate", "together",
                 "breakdown by", "split by", "pirichu"],
    "cohort": ["cohort", "retention", "churn", "repeat", "returning",
               "new vs repeat"],
    "segmentation": ["segment", "tier", "bucket", "band", "category",
                     "group", "class"],
    "ratios": ["ratio", "percentage", "percent", "share", "proportion",
               "rate", "per cent", "sadhaveetham", "pratishat"],
    "growth": ["growth", "increase", "decrease", "decline", "trend",
               "month over month", "year over year", "mom", "yoy",
               "valarchi", "badhat"],
    "statistics": ["distribution", "histogram", "correlation",
                   "outlier", "anomaly", "forecast", "predict",
                   "moving average"],
    "data_quality": ["data quality", "freshness", "completeness",
                     "accuracy", "profiling", "distinct values",
                     "null check"],
    "metadata": ["schema", "tables", "columns", "describe",
                 "what data", "glossary", "metrics", "catalog"],
    "sql_dev": ["sql", "query", "cte", "subquery", "window function",
                "explain", "query plan"],
    "performance": ["slow", "fast", "index", "partition", "timekey",
                    "clustering key", "explain gate", "timeout"],
    "ops": ["backup", "restore", "failover", "replication",
            "restart", "admin", "grant", "revoke"],
    "security": ["password", "permission", "access", "pii", "mask",
                 "tenant", "role", "audit"],
    "data_engineering": ["pipeline", "etl", "ingest", "load",
                         "transform", "schedule", "refresh",
                         "incremental"],
    "output": ["table", "chart", "graph", "report", "export",
               "download", "csv", "json", "summary", "answer"],
    "tamil": ["kaattu", "evvalavu", "ethanai", "motham", "sarasari",
              "oor", "nagar", "maadham", "varumanam", "virpanai",
              "vaadikkaiyaalar", "porul", "indha", "illaama",
              "serthu", "pirichu"],
    "tanglish": ["kaattu", "evlo", "motham", "oorla", "epdi",
                 "enna", "yaaru", "eppo", "seekiram", "konjam",
                 "romba", "nalla", "paarunga"],
    "hindi": ["kitne", "kitna", "dikhao", "batao", "chahiye",
              "sabse", "mahina", "saal", "aaj", "kal", "nahi",
              "aur", "ya", "sirf", "bina"],
    "hinglish": ["kitne orders", "total batao", "top dikhao",
                 "mahine ka", "saal ka", "exclude karo",
                 "group karo", "sort karo", "chart banao"],
}
PREFIXES = ["", "please ", "show ", "give me "]
SUFFIXES = ["", " please"]


def bank():
    out = {}
    for cat, words in CURATED.items():
        seen, rows = set(), []
        for word, prefix, suffix in itertools.product(
                words, PREFIXES, SUFFIXES):
            text = (prefix + word + suffix).strip()
            # prefixes only make sense for request-like phrases
            if prefix and cat not in ("request", "output", "metadata"):
                continue
            if suffix and cat not in ("request",):
                continue
            if text.lower() in seen:
                continue
            seen.add(text.lower())
            rows.append(text)
        out[cat] = rows
    return out


def main():
    data = bank()
    total = sum(len(v) for v in data.values())
    lines = ["", "# ---- generated vocabulary bank "
             "(tools/generate_vocabulary_bank.py) ----",
             "[vocabulary_bank]"]
    for cat, rows in data.items():
        lines.append(f"{cat} = {json.dumps(rows, ensure_ascii=False)}")
    lines += ["", "[universal_understanding]",
              'precedence = ["write_guard", "scope_guard", "correction", '
              '"negation_group_top", "distinct_values", "clarify_bare"]',
              'grounding = "entities/dimensions/measures/values from '
              'catalog only; vocabulary is generic language operators"',
              'clarify_when = "bare ambiguous word or no grounded '
              'entity/dimension/measure"',
              'never_invert_negation = true',
              'never_guess_values = true']
    path = ROOT / "config" / "understanding.toml"
    text = path.read_text()
    marker = "\n# ---- generated vocabulary bank"
    if marker in text:
        text = text[:text.index(marker)]
    path.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"vocabulary bank: {total} entries across {len(data)} "
          f"categories (deduped)")


if __name__ == "__main__":
    main()
