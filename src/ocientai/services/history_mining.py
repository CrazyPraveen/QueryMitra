"""Mine completed-query history as a few-shot source.

Pipeline: fetch recent successful SELECTs (Ocient sys.completed_queries /
sys.completed_queries_persistent, Postgres pg_stat_statements) -> filter
system/internal/failed -> normalise + dedupe by structure with literals
parameterised (privacy) -> rank by frequency/recency -> reverse-generate a
natural-language question (LLM when configured, deterministic template
fallback) -> human approval queue -> approved pairs become few-shot examples
+ training data tagged source=history with table tags.
"""
import re
from collections import Counter
from ocientai.core.logging_setup import get_logger
log = get_logger('history_mining')

from ocientai.services.tuning import tune_list

SYSTEM_MARKERS = tuple(tune_list("history", "system_markers",
    ["sys.", "information_schema", "pg_catalog", "pg_stat",
     "syscat", "performance_schema", "ocientai"]))
FAILED_MARKERS = tuple(tune_list("history", "failed_markers",
    ["fail", "error", "cancel", "abort", "timeout"]))


def parameterise(sql: str) -> str:
    """Replace literals with ? placeholders (privacy + structural dedupe)."""
    sql = re.sub(r"'(?:[^']|'')*'", "?", sql)                 # string literals
    sql = re.sub(r'"(?:[^"]|"")*"', "?", sql)                # quoted literals
    sql = re.sub(r"\b\d+(?:\.\d+)?\b", "?", sql)             # numeric literals
    sql = re.sub(r"\(\?(?:\s*,\s*\?)+\)", "(?)", sql)        # IN (?, ?, ?) -> IN (?)
    return sql


def normalise(sql: str, redact: bool = True) -> str:
    sql = (sql or "").strip().rstrip(";").strip()
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    if redact:
        sql = parameterise(sql)
    return re.sub(r"\s+", " ", sql).strip().rstrip(";").strip()


def structure_key(sql: str) -> str:
    return normalise(sql, redact=True).lower()


def extract_tables(sql: str) -> list[str]:
    tables = []
    for match in re.finditer(r"\b(?:from|join)\s+\"?\[?(\w+)(?:\.(\w+))?",
                             sql, flags=re.I):
        name = (match.group(2) or match.group(1)).lower()
        if name not in tables and name not in ("select",):
            tables.append(name)
    return tables


def is_candidate(row: dict) -> bool:
    sql = (row.get("sql") or row.get("query") or "").strip()
    if not sql:
        return False
    head = sql.lstrip("(").split(None, 1)[0].lower()
    if head not in ("select", "with"):
        return False
    lowered = sql.lower()
    if any(marker in lowered for marker in SYSTEM_MARKERS):
        return False
    for field in ("status", "state", "reason", "error"):
        value = str(row.get(field) or "").lower()
        if value and any(marker in value for marker in FAILED_MARKERS):
            return False
    if "***" in sql:  # fully redacted by the DB: not usable as an example
        return False
    return True


def template_question(sql: str) -> str:
    """Deterministic NL question from tables/aggregates/filters/grouping."""
    tables = extract_tables(sql)
    table = tables[0].replace("_", " ") if tables else "the data"
    lowered = sql.lower()
    agg = re.search(r"\b(count|sum|avg|min|max)\s*\(\s*(?:distinct\s+)?([\w.*]+)",
                    lowered)
    group = re.search(r"group\s+by\s+([\w.]+)", lowered)
    filters = re.findall(r"where\s+([\w.]+)\s*(?:=|>|<|>=|<=|<>|!=|in\b|like\b)",
                         lowered)
    if agg and agg.group(1) == "count":
        subject = f"how many {table} are there"
    elif agg:
        verb = {"sum": "total", "avg": "average", "min": "minimum",
                "max": "maximum"}[agg.group(1)]
        subject = f"what is the {verb} {agg.group(2).split('.')[-1].replace('_', ' ')} in {table}"
    else:
        subject = f"show {table}"
    if group:
        subject += f" by {group.group(1).split('.')[-1].replace('_', ' ')}"
    if filters:
        subject += " filtered by " + ", ".join(
            f.split(".")[-1].replace("_", " ") for f in filters[:3])
    if len(tables) > 1:
        subject += " joined with " + ", ".join(t.replace("_", " ") for t in tables[1:])
    return subject + "?"


def reverse_question(sql: str, llm=None) -> str:
    """LLM-generated question when a real provider is configured, else template."""
    if llm is not None and hasattr(llm, "generate_text"):
        try:
            text = llm.generate_text(
                "Write one short natural-language question that this SQL answers. "
                "Reply with the question only.",
                f"SQL: {sql}")
            text = text.strip().strip('"')
            if 5 <= len(text) <= 300:
                return text if text.endswith("?") else text + "?"
        except Exception as exc:
            log.warning('question generation failed, using template: %s', exc)
    return template_question(sql)


def _rank_structures(rows, redact, min_frequency):
    # filter -> normalise -> dedupe by structure, rank frequency + recency
    structures: dict[str, dict] = {}
    kept = 0
    for position, row in enumerate(rows):
        if not is_candidate(row):
            continue
        kept += 1
        raw_sql = row.get("sql") or row.get("query")
        key = structure_key(raw_sql)
        entry = structures.setdefault(key, {
            "sql": normalise(raw_sql, redact=redact), "frequency": 0,
            "calls": 0, "recency": 0})
        entry["frequency"] += 1
        entry["calls"] += int(row.get("calls") or 0)
        entry["recency"] = max(entry["recency"], len(rows) - position)
    ranked = [e for e in structures.values()
              if max(e["frequency"], e["calls"]) >= min_frequency]
    for entry in ranked:
        entry["score"] = round(max(entry["frequency"], entry["calls"])
                               + entry["recency"] / max(len(rows), 1), 3)
    ranked.sort(key=lambda e: -e["score"])
    return structures, kept, ranked


def mine_history(adapter, store, config, llm=None, rows: list[dict] | None = None) -> dict:
    settings = getattr(config, "history_mining", None) or {}
    if not settings.get("enabled", True):
        return {"enabled": False, "queued": 0, "candidates": []}
    if rows is None:
        fetch = getattr(adapter, "fetch_query_history", None)
        rows = fetch(limit=int(settings.get("limit", 2000)),
                     source=settings.get("source", "auto")) if fetch else []
    redact = bool(settings.get("redact_literals", True))
    min_frequency = int(settings.get("min_frequency", 1))
    max_candidates = int(settings.get("max_candidates", 200))

    structures, kept, ranked = _rank_structures(rows, redact,
                                                min_frequency)
    existing = {structure_key(e["sql"]) for e in store.examples()}
    queued, auto_approved, candidates = 0, 0, []
    for entry in ranked[:max_candidates]:
        key = structure_key(entry["sql"])
        if key in existing:
            continue
        question = reverse_question(entry["sql"], llm=llm)
        tables = extract_tables(entry["sql"])
        candidate_id = store.queue_history_candidate(
            question, entry["sql"], key, tables,
            max(entry["frequency"], entry["calls"]), entry["score"])
        if candidate_id is None:
            continue  # already queued/decided in an earlier run
        queued += 1
        threshold = float(settings.get("auto_approve_threshold", 0) or 0)
        auto = bool(settings.get("auto_approve", False)) or (
            threshold > 0 and entry["score"] >= threshold)
        candidates.append({"id": candidate_id, "question": question,
                           "sql": entry["sql"], "tables": tables,
                           "frequency": entry["frequency"], "score": entry["score"],
                           "auto_approved": auto})
        if auto:
            store.decide_history_candidate(candidate_id, approve=True)
            auto_approved += 1
    store.log_run("history_mining", "ok",
                  f"{len(rows)} fetched, {kept} candidates, {queued} queued")
    return {"enabled": True, "fetched": len(rows), "kept": kept,
            "structures": len(structures), "queued": queued,
            "auto_approved": auto_approved,
            "candidates": candidates}
