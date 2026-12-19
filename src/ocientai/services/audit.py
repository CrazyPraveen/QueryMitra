"""AUDIT.md feasible items (v1.2): output guardrail, column allow/deny,
sensitive-literal detection, glossary conflicts, OSI YAML round-trip,
profiling statistics, hierarchical retrieval + recall@k, hard-example
mining / edit-as-DPO / decontamination, scheduled report digest."""
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from ocientai.core.logging_setup import get_logger
log = get_logger("audit")

# ------------------------------------------------------ output guardrail
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*%?")
# Dates/times are labels, not measurements: strip them before scanning so
# "2025-01-24" does not become invented numbers 2025 / -1 / -24.
_DATETIME = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}:\d{2}(:\d{2})?\b")


def _numbers_in(text: str) -> list[float]:
    out = []
    for token in _NUMBER.findall(_DATETIME.sub(" ", text or "")):
        try:
            out.append(float(token.replace(",", "").rstrip("%")))
        except ValueError:
            log.debug("skipping unparseable number token: %r", token)
    return out


def _allowed_numbers(rows: list) -> set[float]:
    """Numbers narration may legitimately cite: cell values (incl. numbers
    inside date/label strings), row count, sums/means/min/max/median,
    shares %, pairwise differences of column aggregates, and rounded
    forms (0/1/2 dp, nearest 10/100/1000) of all of those."""
    allowed = {float(len(rows))}
    for row in rows:
        for v in row:
            if isinstance(v, (int, float)):
                allowed.add(float(v))
            elif isinstance(v, str):
                allowed.update(_numbers_in(v))
                for part in re.findall(r"\d{4}", v):  # years in labels
                    allowed.add(float(part))
    if rows:
        for idx in range(len(rows[0])):
            vals = [float(r[idx]) for r in rows if isinstance(r[idx], (int, float))]
            if not vals:
                continue
            total = sum(vals)
            aggregates = [total, statistics.mean(vals), min(vals), max(vals),
                          statistics.median(vals)]
            allowed.update(aggregates)
            allowed.update(a - b for a in aggregates for b in aggregates)
            if total:
                allowed |= {v / total * 100 for v in vals}
            if len(vals) >= 2 and vals[0]:
                allowed.add((vals[-1] - vals[0]) / abs(vals[0]) * 100)
    rounded = set()
    for a in allowed:
        rounded.update({round(a), round(a, 1), round(a, 2),
                        round(a, -1), round(a, -2), round(a, -3)})
    return allowed | rounded


def verify_narration_numbers(texts: list[str], rows: list,
                             tolerance: float = 0.51) -> dict:
    """Flag only truly fabricated numbers in narration/insights.

    Years (1900-2100), small integers (counts, ranks, top-N, days) and
    anything derivable from the rows (see _allowed_numbers) pass.
    """
    allowed = _allowed_numbers(rows)
    invented = []
    for text in texts:
        for number in _numbers_in(text):
            if number == int(number) and (abs(number) <= 31
                                          or 1900 <= number <= 2100):
                continue  # counts/ranks/days and calendar years
            if not any(abs(number - a) <= tolerance or
                       (a and abs(number - a) / abs(a) <= 0.01) for a in allowed):
                invented.append(number)
    return {"ok": not invented, "invented_numbers": invented,
            "checked_texts": len(texts)}


# ------------------------------------------------- column allow/deny roles
def column_access_check(sql: str, role: str, config) -> dict:
    """Config [future] role_deny_columns = {analyst = ["customers.email"]}
    and role_allow_columns = {analyst = ["orders.*"]} (allow = whitelist)."""
    future = getattr(config, "future", None) or {}
    deny = (future.get("role_deny_columns") or {}).get(role, [])
    allow = (future.get("role_allow_columns") or {}).get(role, [])
    lowered = (sql or "").lower()
    blocked = []
    for pattern in deny:
        col = pattern.split(".")[-1].lower()
        if re.search(rf"\b{re.escape(col)}\b", lowered) or "select *" in lowered:
            blocked.append(pattern)
    if allow and not any(a.endswith(".*") or
                         re.search(rf"\b{re.escape(a.split('.')[-1].lower())}\b", lowered)
                         for a in allow):
        blocked.append(f"no allow-listed column for role '{role}'")
    return {"ok": not blocked, "blocked": blocked, "role": role}


# --------------------------------------------- sensitive literal detection
_SENSITIVE = [
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,})\b")),
    ("password", re.compile(r"\b(password|passwd|pwd)\s*[:=]\s*\S+", re.I)),
    ("card_number", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}", re.I)),
]


def detect_sensitive_literals(question: str) -> dict:
    hits = [name for name, pattern in _SENSITIVE if pattern.search(question or "")]
    redacted = question or ""
    for _name, pattern in _SENSITIVE:
        redacted = pattern.sub("[REDACTED]", redacted)
    return {"found": hits, "redacted_question": redacted,
            "action": "block and warn: never paste secrets into chat" if hits else "ok"}


# ------------------------------------------- glossary synonym conflicts
def synonym_conflicts(glossary, metrics=None) -> list[dict]:
    owners: dict[str, set] = {}
    for term in glossary or []:
        for word in [term.term] + list(term.synonyms):
            owners.setdefault(word.lower(), set()).add(term.maps_to or term.term)
    for metric in metrics or []:
        for word in [metric["name"]] + list(metric.get("synonyms", [])):
            owners.setdefault(word.lower(), set()).add(metric["expression"])
    return [{"word": w, "maps_to": sorted(targets)}
            for w, targets in sorted(owners.items()) if len(targets) > 1]


# ------------------------------------------------------- OSI YAML round-trip
def _yaml_scalar(value) -> str:
    text = str(value)
    return text if re.fullmatch(r"[\w .:/()-]+", text) else \
        "'" + text.replace("'", "''") + "'"


def export_osi_yaml(catalog, glossary, metrics) -> str:
    """Open Semantic Interchange-style YAML (subset, stdlib emitter)."""
    lines = ["semantic_model:", "  name: ocientai", "  datasets:"]
    for table in catalog.tables if catalog else []:
        lines.append(f"    - name: {_yaml_scalar(table.name)}")
        lines.append(f"      source: {_yaml_scalar(table.qualified)}")
        if table.time_key:
            lines.append(f"      time_key: {_yaml_scalar(table.time_key)}")
        lines.append("      fields:")
        for col in table.columns:
            lines.append(f"        - name: {_yaml_scalar(col.name)}")
            lines.append(f"          type: {_yaml_scalar(col.data_type or 'TEXT')}")
    lines.append("  metrics:")
    for metric in metrics or []:
        lines.append(f"    - name: {_yaml_scalar(metric['name'])}")
        lines.append(f"      expression: {_yaml_scalar(metric['expression'])}")
    lines.append("  glossary:")
    for term in glossary or []:
        lines.append(f"    - term: {_yaml_scalar(term.term)}")
        lines.append(f"      maps_to: {_yaml_scalar(term.maps_to)}")
        if term.synonyms:
            lines.append("      synonyms: [" +
                         ", ".join(_yaml_scalar(s) for s in term.synonyms) + "]")
    return "\n".join(lines) + "\n"


def import_osi_yaml(text: str) -> dict:
    """Parse the OSI subset export_osi_yaml emits (datasets/metrics/glossary)."""
    datasets, metrics, glossary = [], [], []
    section, current = None, None
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if stripped in ("datasets:", "metrics:", "glossary:"):
            section, current = stripped[:-1], None
            continue
        indent = len(line) - len(line.lstrip())
        m = re.match(r"-\s+(name|term):\s*(.+)", stripped)
        if m and section and indent <= 4:  # fields are nested deeper
            current = {m.group(1): m.group(2).strip("'")}
            {"datasets": datasets, "metrics": metrics,
             "glossary": glossary}[section].append(current)
            continue
        m = re.match(r"(source|time_key|expression|maps_to):\s*(.+)", stripped)
        if m and current is not None:
            current[m.group(1)] = m.group(2).strip("'")
        m = re.match(r"synonyms:\s*\[(.*)\]", stripped)
        if m and current is not None:
            current["synonyms"] = [s.strip().strip("'")
                                   for s in m.group(1).split(",") if s.strip()]
    return {"datasets": datasets, "metrics": metrics, "glossary": glossary}


# ------------------------------------------------ profiling statistics
def column_entropy(values: list) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = len(values)
    return round(-sum((c / total) * math.log2(c / total) for c in counts.values()), 4)


def histogram(values: list, buckets: int = 10) -> list[dict]:
    nums = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not nums:
        return []
    lo, hi = nums[0], nums[-1]
    if lo == hi:
        return [{"min": lo, "max": hi, "count": len(nums)}]
    width = (hi - lo) / buckets
    out = []
    for i in range(buckets):
        start, end = lo + i * width, lo + (i + 1) * width
        count = sum(1 for v in nums if start <= v < end or (i == buckets - 1 and v == hi))
        out.append({"min": round(start, 2), "max": round(end, 2), "count": count})
    return out


def enrich_profile(table, now=None) -> dict:
    """Cardinality ratio, entropy, histogram, freshness, DQ score per table."""
    now = now or datetime.now(timezone.utc)
    scores = []
    for col in table.columns:
        values = col.sample_values or col.distinct_values or []
        col.entropy = column_entropy(values)
        col.cardinality_ratio = round(
            (col.distinct_count or 0) / table.row_count, 4) if table.row_count else None
        col.histogram = histogram(values)
        null_penalty = (col.null_pct or 0) / 100
        dup_penalty = 0.0
        if col.is_primary_key and table.row_count and col.distinct_count:
            dup_penalty = max(0.0, 1 - col.distinct_count / table.row_count)
        col.quality_score = round(max(0.0, 1 - null_penalty - dup_penalty), 3)
        scores.append(col.quality_score)
    table.quality_score = round(statistics.mean(scores), 3) if scores else None
    table.freshness = {"profiled_at": now.isoformat(timespec="seconds"),
                       "row_count": table.row_count,
                       "sampled": table.profile_sampled}
    return {"table": table.name, "quality_score": table.quality_score,
            "freshness": table.freshness}


# --------------------------------------- hierarchical retrieval + recall
def hierarchical_link(question: str, catalog, glossary, top_k: int = 8) -> dict:
    """DB -> schema -> table -> column staged retrieval with trace."""
    from ocientai.services.retrieval import BM25, _table_document
    schemas = sorted({t.schema for t in catalog.tables})
    schema_scores = BM25(schemas).scores(question) if schemas else []
    ranked_schemas = [s for _sc, s in sorted(zip(schema_scores, schemas),
                                             key=lambda p: -p[0])]
    docs = [_table_document(t, glossary) for t in catalog.tables]
    scores = BM25(docs).scores(question)
    ranked = sorted(zip(scores, catalog.tables), key=lambda p: -p[0])
    chosen = [t for s, t in ranked if s > 0][:top_k] or [ranked[0][1]]
    columns = {}
    for table in chosen:
        col_docs = [f"{c.name} {c.comment}" for c in table.columns]
        col_scores = BM25(col_docs).scores(question)
        columns[table.name] = [c.name for _s, c in
                               sorted(zip(col_scores, table.columns),
                                      key=lambda p: -p[0])[:8]]
    return {"schemas_ranked": ranked_schemas,
            "tables": [t.name for t in chosen], "columns": columns}


def retrieval_recall_at_k(cases: list[dict], catalog, glossary,
                          ks=(1, 3, 5, 8)) -> dict:
    """cases: [{question, gold_tables:[...]}] -> recall@k of schema linking."""
    from ocientai.services.retrieval import link_schema
    hits = {k: 0 for k in ks}
    for case in cases:
        ranked = [t.name for t in link_schema(case["question"], catalog,
                                              glossary, top_k=max(ks))]
        gold = set(case["gold_tables"])
        for k in ks:
            if gold & set(ranked[:k]):
                hits[k] += 1
    total = max(len(cases), 1)
    return {f"recall@{k}": round(hits[k] / total, 3) for k in ks} | {"cases": len(cases)}


# --------------------------------- hard examples / edit-DPO / decontaminate
def mine_hard_examples(store) -> list[dict]:
    """Critic rejections, abstentions, errors and negative feedback from the
    question log become hard training candidates."""
    hard = []
    for row in store.history(limit=500):
        if row.get("outcome") in ("error", "abstained", "blocked_guard",
                                  "blocked_cost") or row.get("feedback") == -1:
            hard.append({"question": row["question"], "bad_sql": row.get("sql"),
                         "outcome": row.get("outcome"),
                         "source": "hard_example_mining"})
    for item in store.active_learning_queue():
        hard.append({"question": item["question"], "bad_sql": item.get("sql"),
                     "outcome": "low_confidence", "source": "active_learning"})
    return hard


def edit_to_dpo(question: str, original_sql: str, edited_sql: str) -> dict | None:
    if not edited_sql or edited_sql.strip() == (original_sql or "").strip():
        return None
    return {"prompt": question, "chosen": edited_sql, "rejected": original_sql,
            "source": "user_edit"}


def decontamination_check(train_questions: list[str],
                          golden_questions: list[str]) -> dict:
    golden = {q.lower().strip() for q in golden_questions}
    leaked = [q for q in train_questions if q.lower().strip() in golden]
    return {"ok": not leaked, "leaked": leaked,
            "train_size": len(train_questions), "golden_size": len(golden)}


# ------------------------------------------------ scheduled report digest
def report_digest(store, config=None) -> dict:
    analytics = store.question_analytics()
    alerts = store.alerts(limit=10)
    metrics = store.load_metrics()
    lines = [f"# OcientAI digest — {datetime.now(timezone.utc).date()}",
             f"Questions logged: {analytics.get('total', 0)}",
             f"Outcomes: {analytics.get('by_outcome', {})}",
             f"Avg latency: {analytics.get('avg_latency_ms', 0)} ms",
             f"Metrics tracked: {len(metrics)}",
             f"Active alerts: {len(alerts)}"]
    lines += [f"- ⚠ {a['message']}" for a in alerts]
    top = analytics.get("top_repeated", [])[:5]
    if top:
        lines.append("Top repeated questions:")
        lines += [f"- {t['question']} ({t['count']}x)" for t in top]
    return {"digest_markdown": "\n".join(lines), "alerts": alerts,
            "analytics": analytics}
