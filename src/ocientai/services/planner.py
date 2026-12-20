"""Layer 1+7: query planner/decomposition + conversation follow-up resolution."""
import re

from ocientai.services.tuning import tune

COMPLEX = re.compile(tune("planner", "complex_pattern",
    r"\b(compare|versus|vs\.?|growth|trend|month over month|year over year|"
    r"top \d+ .* (and|with)|average .* per|ratio|percentage|share of|"
    r"who .* most|repeat|retention|churn)\b"), re.I)
FOLLOWUP = re.compile(tune("planner", "followup_pattern",
    r"^\s*(only|just|now|and|also|same|filter|break ?down|split|group|"
    r"compare|what about|how about)\b"), re.I)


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


def _value_aliases(tenant_id: str = "") -> dict:
    try:
        from ocientai.services.understanding_config import (
            load_understanding_config)
        return {str(k).lower(): str(v).lower() for k, v in
                (load_understanding_config(tenant_id=tenant_id).mapping(
                    "value_aliases") or {}).items()}
    except Exception:
        return {}


def _prev_tables(prev: dict, catalog) -> list:
    """Tables the previous turn touched: FROM/JOIN in its SQL, else the
    table named in its question."""
    if catalog is None:
        return []
    sql = (prev.get("sql") or "").lower()
    names = re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", sql)
    tables = [catalog.table(n) for n in names if catalog.table(n)]
    if tables:
        return tables
    table = _prev_table(prev, catalog)
    return [table] if table else []


def _prev_dimension(prev: dict) -> str:
    """Column the previous turn grouped by, from its SQL or question."""
    sql = (prev.get("sql") or "").lower()
    m = re.search(r"\bgroup by\s+(?:[a-z_][a-z0-9_]*\.)?([a-z_][a-z0-9_]*)",
                  sql)
    if m:
        return m.group(1)
    m = re.search(r"\bby\s+([a-z_][a-z0-9_]*)\b",
                  (prev.get("question") or "").lower())
    return m.group(1) if m else ""


def _ground_value(candidate: str, prev: dict, catalog,
                  tenant_id: str = ""):
    """Ground a bare value against profiled distinct values, preferring
    the previous dimension, then previous tables (incl. joins), then —
    only when the previous entity is unknown — a unique catalog table.
    Returns (canonical_value, table_name, column_name) or None."""
    if catalog is None or not candidate:
        return None
    cand = candidate.strip().strip("'\"").lower()
    cand = _value_aliases(tenant_id).get(cand, cand)
    prev_tables = _prev_tables(prev, catalog)
    dim = _prev_dimension(prev)
    tiers = []
    if dim:
        tiers.append([(t, c) for t in (prev_tables or catalog.tables)
                      for c in t.columns if c.name.lower() == dim])
    if prev_tables:
        tiers.append([(t, c) for t in prev_tables for c in t.columns])
    else:
        tiers.append([(t, c) for t in catalog.tables for c in t.columns])
    for tier in tiers:
        hits = [(str(v), t.name, c.name) for t, c in tier
                for v in (c.distinct_values or [])
                if str(v).lower() == cand]
        if hits:
            if not prev_tables and len({h[1] for h in hits}) > 1:
                return None  # ambiguous across tables, no context
            return hits[0]
    return None


def _value_only_candidate(question: str, cfg: dict) -> str:
    """Candidate value phrase of a value-only follow-up, or ''.
    Shape only — grounding against the catalog decides (see
    _ground_value), so 'show revenue' is never hijacked."""
    q = re.sub(r"\s+", " ", (question or "").lower()).strip(" ?.!,")
    if not q or len(q.split()) > int(cfg.get("value_only_max_words", 6) or 6):
        return ""
    prefixes = sorted(cfg.get("value_only_prefixes") or [],
                      key=len, reverse=True)
    suffixes = sorted(cfg.get("value_only_suffixes") or [],
                      key=len, reverse=True)
    core, shaped = q, False
    for suffix in suffixes:
        if core.endswith(" " + suffix) and len(core) > len(suffix) + 1:
            core = core[: -len(suffix)].strip()
            shaped = True
            break
    for prefix in prefixes:
        if core == prefix:
            return ""
        if core.startswith(prefix + " "):
            core = core[len(prefix):].strip()
            shaped = True
            break
    if not core or core in ("it", "this", "that", "them", "all"):
        return ""
    # bare value ("retail", "Chennai?") is allowed: grounding is exact
    return core if (shaped or len(core.split()) <= 3) else ""


def _resolve_value_only(question: str, prev: dict, prev_q: str,
                        catalog, cfg: dict, tenant_id: str = ""):
    """Rewrite 'Show retail alone' & friends to inherit the previous
    question with an 'only <value>' filter, or None if the value does
    not ground in the previous dimension/entity."""
    candidate = _value_only_candidate(question, cfg)
    if not candidate:
        return None
    parts = [p.strip() for p in re.split(r"\s+and\s+|,", candidate)
             if p.strip()]
    grounded = [_ground_value(p, prev, catalog, tenant_id) for p in parts]
    if not grounded or any(g is None for g in grounded):
        return None
    base = prev_q
    # Replacing a value on the same column replaces the old filter
    # ("only Chennai" then "show Mumbai alone"), never ANDs them.
    m = re.search(r"\s+—\s+follow-up:\s+(?:only|just|exclude|excluding|"
                  r"without)\s+(.+)$", base, flags=re.I)
    if m:
        old = _ground_value(m.group(1).strip(), prev, catalog, tenant_id)
        if old and old[1:] == grounded[0][1:]:
            base = base[:m.start()].strip()
    else:
        m = re.search(r"\s+only\s+([a-z0-9_ ]+)$", base, flags=re.I)
        if m:
            old = _ground_value(m.group(1).strip(), prev, catalog,
                                tenant_id)
            if old and old[1:] == grounded[0][1:]:
                base = base[:m.start()].strip()
    values = " and ".join(g[0] for g in grounded)
    return f"{base} — follow-up: only {values}"


def _value_only_blocked(question: str, catalog, cfg: dict,
                        tenant_id: str = "") -> bool:
    """Strong value-only shape ("Show Atlantis alone", "only Atlantis")
    whose value exists nowhere in the catalog: do not inherit the
    previous question and silently drop the filter — let it clarify."""
    if catalog is None:
        return False
    candidate = _value_only_candidate(question, cfg)
    if not candidate:
        return False
    q = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    strong = bool(re.search(r"\b(alone|only)$", q)
                  or re.match(r"(filter to|filter for|restrict to|"
                              r"limit to)\b", q)
                  or (re.match(r"(only|just)\b", q)
                      and len(candidate.split()) == 1))
    if not strong:
        return False
    never = set(cfg.get("value_only_never_block") or [])
    identifiers = set()
    for table in catalog.tables:
        identifiers.update({table.name.lower(),
                            _singular(table.name.lower())})
        identifiers.update(c.name.lower() for c in table.columns)
    aliases = _value_aliases(tenant_id)
    for part in re.split(r"\s+and\s+|,", candidate):
        part = part.strip()
        if not part or part in never or part in identifiers:
            continue
        canon = aliases.get(part, part)
        if not any(str(v).lower() == canon for t in catalog.tables
                   for c in t.columns for v in (c.distinct_values or [])):
            return True
    return False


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
    if _value_only_candidate(question, cfg) and (
            re.search(r"\b(alone|only)$", q)
            or re.match(r"(show|give|display|filter)\b", q)):
        return "value_only"
    if re.match(r"(only|just|filter( to)?|exclude|excluding|without|"
                r"not|remove|same( but| for)?|instead|but|and|also|now)\b",
                q):
        return "constraint"
    if re.match(r"compare\b", q) and len(q.split()) <= 6:
        return "constraint"
    return ""


def _value_only_result(question, prev, prev_q, catalog, cfg, tenant_id,
                       kind):
    """Value-only follow-ups ("Show retail alone", "retail only",
    "what about Mumbai", "and app?", bare "retail"): ground the
    value in the previous dimension/entity before dimension-switch
    or generic constraint handling can misread it. Ungrounded text
    falls through untouched (None)."""
    if kind not in ("explain", "again", "remove_filters", "breakdown",
                    "top_n", "more", "chart"):
        rewritten = _resolve_value_only(question, prev, prev_q, catalog,
                                        cfg, tenant_id)
        if rewritten:
            return rewritten, True
        if _value_only_blocked(question, catalog, cfg, tenant_id):
            return question, False
    return None


def _followup_breakdown(low, prev_q, prev, catalog, cfg):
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


def _followup_top_n(low, prev_q):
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
    return None


def _followup_more(prev_q, cfg):
    m = re.search(r"\b(top|bottom|first|last)\s+(\d+)\b", prev_q,
                  flags=re.I)
    mult = int(cfg.get("more_multiplier", 2) or 2)
    default = int(cfg.get("more_default_limit", 20) or 20)
    if m:
        n = int(m.group(2)) * mult
        return (f"{_strip_top(prev_q)} {m.group(1).lower()} {n}",
                True)
    return f"{prev_q} top {default}", True


def _followup_chart(low, prev_q, prev, catalog, cfg):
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
    cfg = _followup_cfg(tenant_id)
    value_only = _value_only_result(question, prev, prev_q, catalog, cfg,
                                    tenant_id, kind)
    if value_only is not None:
        return value_only
    if not kind:
        # legacy starters with a catalog link still count
        if not FOLLOWUP.search(question):
            return question, False
        kind = "constraint"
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
        return _followup_breakdown(low, prev_q, prev, catalog, cfg)
    if kind == "dimension":
        switch = re.match(r"(?:what about|how about|by|split by|group by)"
                          r"\s+(.+?)$", cleaned, flags=re.I)
        if switch:
            return f"{prev_q} by {switch.group(1)}", True
    if kind == "top_n":
        top_n = _followup_top_n(low, prev_q)
        if top_n is not None:
            return top_n
    if kind == "more":
        return _followup_more(prev_q, cfg)
    if kind == "chart":
        return _followup_chart(low, prev_q, prev, catalog, cfg)
    # constraint: only/exclude/without/same but/and/now/compare...
    cleaned = re.sub(r"^same\s+(but|for)\s+", "", cleaned, flags=re.I)
    return f"{prev_q} — follow-up: {cleaned}", True
