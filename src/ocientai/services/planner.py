"""Layer 1+7: query planner/decomposition + conversation follow-up resolution."""
import re

COMPLEX = re.compile(
    r"\b(compare|versus|vs\.?|growth|trend|month over month|year over year|"
    r"top \d+ .* (and|with)|average .* per|ratio|percentage|share of|"
    r"who .* most|repeat|retention|churn)\b", re.I)
FOLLOWUP = re.compile(
    r"^\s*(only|just|now|and|also|same|filter|break ?down|split|group|"
    r"compare|what about|how about)\b", re.I)


def plan_question(question: str, tables, metrics=None) -> dict:
    """Decompose into steps the generator must follow (CTE-shaped plan)."""
    steps = ["1. Identify the measure and filters from the question and glossary."]
    q = question.lower()
    names = [t.name for t in tables]
    if len(names) > 1:
        steps.append(f"2. Join only needed tables ({', '.join(names)}) via catalog join keys; "
                     "aggregate before joining to avoid fan-out.")
    if re.search(r"\bby \w+", q):
        steps.append("3. GROUP BY the requested dimension; ORDER BY the measure DESC.")
    if COMPLEX.search(question):
        steps.append("4. Complex question: build a CTE per sub-question "
                     "(base aggregation, comparison/previous period, ratio), "
                     "then compose the final SELECT from the CTEs.")
    if metrics:
        steps.append("5. Reuse semantic metric expressions exactly: "
                     + ", ".join(m["name"] for m in metrics) + ".")
    steps.append("Return one read-only SELECT/WITH in the structured JSON.")
    return {"complex": bool(COMPLEX.search(question)), "steps": steps,
            "tables": names}


def plan_prompt(plan: dict) -> str:
    return "PLAN:\n" + "\n".join(plan["steps"])


def _followup_cfg(tenant_id: str = "") -> dict:
    try:
        from ocientai.services.understanding_config import (
            load_understanding_config)
        return load_understanding_config(tenant_id=tenant_id).mapping(
            "followup")
    except Exception:
        return {}


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and not word.endswith(
        ("ss", "us", "is")) and len(word) > 3 else word


def _prev_table(prev: dict, catalog):
    """Table the previous turn was about: its SQL FROM first, then the
    first catalog table named in the previous question."""
    if catalog is None:
        return None
    sql = (prev.get("sql") or "").lower()
    m = re.search(r"\bfrom\s+([a-z_][a-z0-9_]*)", sql)
    if m and catalog.table(m.group(1)):
        return catalog.table(m.group(1))
    q = " " + (prev.get("question") or "").lower() + " "
    hits = []
    for table in catalog.tables:
        for form in (table.name, _singular(table.name)):
            idx = q.find(f" {form} ")
            if idx >= 0:
                hits.append((idx, table))
                break
    return min(hits)[1] if hits else None


def _generic_dimension(prev: dict, catalog, cfg: dict) -> str:
    """Best breakdown dimension for the previous entity: a low-cardinality
    non-key/non-PII column, dimension-hint names first. Catalog-driven,
    so it works on any connected database."""
    table = _prev_table(prev, catalog)
    if table is None:
        return ""
    prev_q = (prev.get("question") or "").lower()
    hints = cfg.get("dimension_hints") or []
    scored = []
    for col in table.columns:
        name = col.name.lower()
        if col.is_primary_key or name.endswith("_id") or col.pii_tag:
            continue
        if any(h in name for h in ("email", "phone", "name", "address",
                                   "_ts", "_date", "date", "time")):
            continue
        if any(t in (col.data_type or "").lower() for t in
               ("int", "real", "float", "double", "decimal", "numeric")):
            continue
        if f"by {name.replace('_', ' ')}" in prev_q or \
                f"by {name}" in prev_q:
            continue  # already grouped by it; pick another
        prev_sql = (prev.get("sql") or "").lower()
        if re.search(r"group by\s+(?:\w+\.)?" + re.escape(name)
                     + r"\b", prev_sql):
            continue
        score = 0
        if any(name == h or name.endswith("_" + h) for h in hints):
            score += 4
        dc = col.distinct_count
        if dc is not None and 2 <= dc <= 50:
            score += 3
        elif dc is not None and dc > 50:
            score -= 2
        if col.distinct_values:
            score += 1
        scored.append((-score, name))
    return min(scored)[1].replace("_", " ") if scored else ""


def _strip_top(q: str) -> str:
    return re.sub(r"\b(top|bottom|first|last)\s+\d+\b", "", q,
                  flags=re.I).strip()


def _strip_filters(q: str) -> str:
    # drop trailing follow-up constraint segments, keep the base question
    q = re.split(r"\s+—\s+follow-up:", q)[0]
    q = re.sub(r"\s+only\s+.+$", "", q, flags=re.I)
    q = re.sub(r"\s+(exclude|excluding|without)\s+.+$", "", q, flags=re.I)
    return q.strip()


def followup_kind(question: str, tenant_id: str = "") -> str:
    """Classify a short turn as a follow-up kind, or '' if standalone.
    Phrases come from config/understanding.toml [followup]."""
    cfg = _followup_cfg(tenant_id)
    q = re.sub(r"\s+", " ", (question or "").lower()).strip(" ?.!,")
    if not q:
        return ""
    def has(phrases):
        return any(re.search(r"\b" + re.escape(p) + r"\b", q)
                   for p in phrases or [])
    if q in (cfg.get("explain_phrases") or []) or \
            re.match(r"(why|how come|explain)\b", q) and len(q.split()) <= 5:
        return "explain"
    if has(cfg.get("remove_filter_phrases")):
        return "remove_filters"
    if has(cfg.get("breakdown_phrases")):
        return "breakdown"
    if re.match(r"(by|split by|group by|what about|how about)\s+\S+", q):
        return "dimension"
    if re.match(r"(top|bottom|first|last|limit)\s+\d+$", q) or \
            re.match(r"(show\s+)?(top|bottom)\s+\d+\s*(only)?$", q):
        return "top_n"
    chart_words = ("pie", "bar", "line", "donut", "doughnut", "chart",
                   "graph", "plot", "visualise", "visualize")
    if has(cfg.get("chart_phrases")) or (
            any(w in q.split() for w in chart_words)
            and len(q.split()) <= 6
            and (re.search(r"\b(it|this|that|as|in)\b", q)
                 or re.fullmatch(
                     r"(pie|bar|line|donut|doughnut|area|scatter)?\s*"
                     r"(chart|graph|plot)( please)?", q))):
        return "chart"
    if q in (cfg.get("more_phrases") or []) or \
            re.match(r"(show\s+)?(more|next|all)\b", q) and \
            len(q.split()) <= 4:
        return "more"
    if q in (cfg.get("again_phrases") or []):
        return "again"
    if re.match(r"(only|just|filter( to)?|exclude|excluding|without|"
                r"not|remove|same( but| for)?|instead|but|and|also|now)\b",
                q):
        return "constraint"
    if re.match(r"compare\b", q) and len(q.split()) <= 6:
        return "constraint"
    return ""


def resolve_followup(question: str, history: list[dict], catalog=None,
                     tenant_id: str = "") -> tuple[str, bool]:
    """Rewrite a follow-up against the previous turn so it is a
    self-contained question inheriting entity/measure/filters.
    Returns (question, is_followup). Follow-ups are in-scope by
    construction: the caller must not scope-reject them."""
    if not history:
        return question, False
    prev = history[0]  # most recent first
    prev_q = (prev.get("question") or "").strip()
    if not prev_q:
        return question, False
    kind = followup_kind(question, tenant_id)
    if not kind:
        # legacy starters with a catalog link still count
        if not FOLLOWUP.search(question):
            return question, False
        kind = "constraint"
    cfg = _followup_cfg(tenant_id)
    cleaned = re.sub(r"^\s*(now|and|also)\s+", "", question.strip(),
                     flags=re.I).strip(" ?")
    low = cleaned.lower()
    if kind == "again":
        return prev_q, True
    if kind == "explain":
        return prev_q, True  # chat answers from stored turn; see chat.py
    if kind == "remove_filters":
        return _strip_filters(prev_q), True
    if kind == "breakdown":
        # "Break this down by a dimension" / "by city" / bare "details"
        m = re.search(r"\bby\s+([a-z_ ]+)$", low)
        dim = ""
        if m:
            cand = m.group(1).strip()
            if cand not in (cfg.get("generic_dimension_words") or []):
                dim = cand
        if not dim:
            dim = _generic_dimension(prev, catalog, cfg)
        if dim:
            return f"{prev_q} by {dim}", True
        return f"{prev_q} by a dimension", True
    if kind == "dimension":
        switch = re.match(r"(?:what about|how about|by|split by|group by)"
                          r"\s+(.+?)$", cleaned, flags=re.I)
        if switch:
            return f"{prev_q} by {switch.group(1)}", True
    if kind == "top_n":
        m = re.search(r"(top|bottom|first|last)\s+(\d+)", low)
        if m:
            # first/last mean top/bottom of the previous ranking, not
            # "first 3 rows of the table"
            word = {"first": "top", "last": "bottom"}.get(
                m.group(1), m.group(1))
            if re.search(r"\b(top|bottom|first|last)\s+\d+\b", prev_q,
                         flags=re.I):
                # replace in place: "top 3 cities ..." -> "top 5 cities"
                # (stripping would orphan the dimension noun)
                return re.sub(r"\b(top|bottom|first|last)\s+\d+\b",
                              f"{word} {m.group(2)}", prev_q, count=1,
                              flags=re.I), True
            return f"{prev_q} {word} {m.group(2)}", True
        m = re.search(r"limit\s+(\d+)", low)
        if m:
            return f"{_strip_top(prev_q)} top {m.group(1)}", True
    if kind == "more":
        m = re.search(r"\b(top|bottom|first|last)\s+(\d+)\b", prev_q,
                      flags=re.I)
        mult = int(cfg.get("more_multiplier", 2) or 2)
        default = int(cfg.get("more_default_limit", 20) or 20)
        if m:
            n = int(m.group(2)) * mult
            return (f"{_strip_top(prev_q)} {m.group(1).lower()} {n}",
                    True)
        return f"{prev_q} top {default}", True
    if kind == "chart":
        chart_type = next((t for t in ("pie", "bar", "line", "donut",
                                       "doughnut", "area", "scatter")
                           if re.search(rf"\b{t}\b", low)), "")
        suffix = f"give as {chart_type} chart" if chart_type else \
            "give as chart"
        # a bare aggregate has nothing to plot: break it down first
        if not re.search(r"\bby\s+\w+", prev_q.lower()):
            dim = _generic_dimension(prev, catalog, cfg)
            if dim:
                return f"{prev_q} by {dim}. {suffix}", True
        return f"{prev_q}. {suffix}", True
    # constraint: only/exclude/without/same but/and/now/compare...
    cleaned = re.sub(r"^same\s+(but|for)\s+", "", cleaned, flags=re.I)
    return f"{prev_q} — follow-up: {cleaned}", True
