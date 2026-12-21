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
    base, segments, chart = _segments(prev_q)
    # Replacing a value on the same column replaces the old filter
    # wherever it sits in the chain, never ANDs/INs them.
    segments = [seg for seg in segments
                if _filter_segment_column(seg, prev, catalog,
                                          tenant_id) != grounded[0][2]]
    values = " and ".join(g[0] for g in grounded)
    segments.append(
        f"only {values} {grounded[0][2].replace('_', ' ')}")
    return _join_segments(base, segments, chart)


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
    if has(cfg.get("remove_filter_phrases")) or re.match(
            r"(remove|clear|drop|without)\b.*\bfilters?\b", q) or \
            re.match(r"(remove|clear|drop) (the )?(filter|constraint)s?$", q):
        return "remove_filters"
    if re.match(r"(sort|order|arrange|rank)\b.*\b(asc|ascending|desc|"
                r"descending)\b", q) or re.fullmatch(
                r"(ascending|descending)( order)?", q) or \
            q in ("reverse order", "reverse the order", "flip the order"):
        return "sort"
    if re.search(r"\b(total|sum|average|avg|count)\b.*\binstead\b", q) \
            or re.match(r"(make it|show|use) (the )?(total|sum|average|"
                        r"avg|count)\b", q) and "instead" in q:
        return "aggregate_switch"
    if re.match(r"(add|include|also show|show also|also add)\b", q) \
            and not re.search(r"\b(column|table|row|user|record|index|"
                              r"constraint|database)\b", q):
        return "add_measure"
    if re.fullmatch(r"(daily|weekly|monthly|quarterly|yearly|annual|"
                    r"by (day|week|month|quarter|year)|show (daily|weekly|"
                    r"monthly|quarterly|yearly)|switch to (daily|weekly|"
                    r"monthly|quarterly|yearly)|"
                    r"(daily|weekly|monthly|quarterly|yearly) instead|"
                    r"instead (daily|weekly|monthly|quarterly|yearly))", q):
        return "granularity"
    if re.fullmatch(r"(only |just |filter to |filter for )?(in )?"
                    r"(january|february|march|april|may|june|july|august|"
                    r"september|october|november|december|jan|feb|mar|apr|"
                    r"jun|jul|aug|sep|sept|oct|nov|dec)"
                    r"( \d{4})?( only)?", q):
        return "month_filter"
    if has(cfg.get("breakdown_phrases")):
        return "breakdown"
    if re.match(r"(by|split by|group by|what about|how about)\s+\S+", q):
        return "dimension"
    if re.match(r"(top|bottom|first|last|limit)\s+\d+$", q) or \
            re.match(r"(show\s+)?(top|bottom)\s+\d+\s*(only)?$", q) or \
            re.match(r"limit (to )?\d+( only)?$", q):
        return "top_n"
    if q in ("pie", "bar", "line", "donut", "doughnut", "area",
             "scatter", "heatmap"):
        return "chart"
    if q in ("total", "sum", "average", "avg", "count", "maximum",
             "max", "minimum", "min"):
        return "aggregate_switch"
    if re.match(r"chart\s+.+\s+by\s+.+$", q):
        return "chart"
    if re.match(r"top\s+\d+\s+.+\s+by\s+.+$", q):
        return "top_n"
    if re.match(r"show counts by\s+.+$", q):
        return "dimension"
    if re.match(r"compare\s+.+\s+with previous period$", q):
        return "constraint"
    if re.match(r"exclude\s+.+\s+and show again$", q):
        return "constraint"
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
                    "top_n", "more", "chart", "sort", "aggregate_switch",
                    "add_measure", "granularity", "month_filter"):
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
    base, segments, chart = _segments(prev_q)
    m = re.search(r"(top|bottom|first|last)\s+(\d+)", low)
    if m:
        # first/last mean top/bottom of the previous ranking, not
        # "first 3 rows of the table"
        word = {"first": "top", "last": "bottom"}.get(
            m.group(1), m.group(1))
        if re.search(r"\b(top|bottom|first|last)\s+\d+\b", base,
                     flags=re.I):
            # replace in place: "top 3 cities ..." -> "top 5 cities"
            # (stripping would orphan the dimension noun)
            base = re.sub(r"\b(top|bottom|first|last)\s+\d+\b",
                          f"{word} {m.group(2)}", base, count=1,
                          flags=re.I)
        else:
            base = f"{base} {word} {m.group(2)}"
        return _join_segments(base, segments, chart), True
    m = re.search(r"limit\s+(?:to\s+)?(\d+)", low)
    if m:
        return _join_segments(f"{_strip_top(base)} top {m.group(1)}",
                              segments, chart), True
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
    prev_q = re.sub(r"\.?\s*give as (\w+ )?chart$", "", prev_q,
                    flags=re.I).strip()
    # a bare aggregate has nothing to plot: break it down first
    # (a grouped/temporal previous SQL already has a dimension)
    if not re.search(r"\bby\s+\w+", prev_q.lower()) and \
            "group by" not in (prev.get("sql") or "").lower():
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
    canonical = _canonical_followup(question, kind, prev, prev_q,
                                    catalog, tenant_id)
    if canonical is not None:
        return canonical, True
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
    # Repeating an already-applied chip/segment is idempotent: never
    # stack the same segment twice (it derails re-composition).
    _base, _segs, _chart = _segments(prev_q)
    if cleaned.lower() in {s.lower() for s in _segs}:
        return prev_q, True
    return f"{prev_q} — follow-up: {cleaned}", True


# ---------------------------------------------------------------------------
# Follow-up transforms: edit the previous turn's SQL + question slots
# generically (catalog-grounded), so a chain accumulates instead of each
# turn re-deriving — and losing — context. Kinds: only-<value> filter
# add/replace, remove filter, chart type, sort asc/desc, top N,
# total<->average switch, add <measure>, granularity switch, only-<month>
# time filter. Nothing is keyed to a table/column/value of any one schema:
# columns and values resolve against the connected catalog + previous SQL.
# ---------------------------------------------------------------------------
_MONTHS = {name: i + 1 for i, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
_MONTHS.update({name[:3]: num for name, num in list(_MONTHS.items())})
_MONTHS["sept"] = 9
_GRAN_WORDS = {"daily": "day", "weekly": "week", "monthly": "month",
               "quarterly": "quarter", "yearly": "year", "annual": "year",
               "day": "day", "week": "week", "month": "month",
               "quarter": "quarter", "year": "year"}
_AGG_WORDS = {"average": "AVG", "avg": "AVG", "mean": "AVG",
              "total": "SUM", "sum": "SUM", "count": "COUNT",
              "maximum": "MAX", "max": "MAX", "minimum": "MIN",
              "min": "MIN"}


def _segments(prev_q: str):
    """(base question, [follow-up segments], chart suffix)."""
    chart = ""
    m = re.search(r"\.?\s*(give as (?:\w+ )?chart)$", prev_q, re.I)
    if m:
        chart = ". " + m.group(1)
        prev_q = prev_q[:m.start()].strip()
    parts = re.split(r"\s+—\s+follow-up:\s+", prev_q)
    return parts[0].strip(), [p.strip() for p in parts[1:] if p.strip()], chart


def _join_segments(base: str, segments: list, chart: str = "") -> str:
    out = base
    for seg in segments:
        out += f" — follow-up: {seg}"
    return out + chart


def _match_column(phrase: str, tables):
    """Best catalog column for a spoken phrase, or None if ambiguous.
    Exact spaced name > column-token prefix ('vendor' -> vendor_id) >
    last token > token subset. Generic over any catalog."""
    phrase = re.sub(r"\s+", " ", (phrase or "").lower()).strip(" ?.,")
    if not phrase or tables is None:
        return None
    words = phrase.split()
    scored = []
    for table in tables:
        for col in table.columns:
            name = col.name.lower()
            spaced = name.replace("_", " ")
            tokens = name.split("_")
            if phrase == spaced or phrase == name:
                score = 100
            elif words == tokens[:len(words)]:
                score = 80
            elif len(words) == 1 and words[0] == tokens[-1]:
                score = 70
            elif set(words) <= set(tokens):
                score = 60
            elif set(tokens) <= set(words):
                score = 50
            else:
                continue
            scored.append((score, table.name, col))
    if not scored:
        return None
    scored.sort(key=lambda item: -item[0])
    best = scored[0]
    rivals = [s for s in scored[1:] if s[0] == best[0]
              and (s[1], s[2].name) != (best[1], best[2].name)]
    if rivals:
        return None  # ambiguous: clarify, never guess a column
    return best[1], best[2]


def _literal(value: str, column) -> str:
    text = str(value).strip()
    numeric_type = any(t in (column.data_type or "").lower() for t in
                       ("int", "real", "float", "double", "decimal",
                        "numeric", "number"))
    if re.fullmatch(r"-?\d+(\.\d+)?", text) and (
            numeric_type or column.name.lower().endswith("_id")):
        return text
    return "'" + text.replace("'", "''") + "'"


def _resolve_value_filter(question: str, prev: dict, catalog,
                          tenant_id: str = ""):
    """Resolve 'only <value> [<column>]' / 'only <column> <value>' /
    grounded bare value to (value, table, column) or None."""
    if catalog is None:
        return None
    original = re.sub(r"\s+", " ", question.strip()).strip(" ?.!," )
    cleaned = re.sub(r"^(only|just|filter to|filter for|restrict to|"
                     r"limit to|show only|show just|show me only|show me|"
                     r"show|give me|give|display)\s+",
                     "", original, flags=re.I).strip()
    cleaned = re.sub(r"\s+(only|alone|please)$", "", cleaned,
                     flags=re.I).strip()
    cleaned = re.sub(r"^(exclude|excluding|without|not|remove)\s+", "",
                     cleaned, flags=re.I).strip()
    cleaned = re.sub(r"^(exclude|excluding|without)\s+", "",
                     cleaned, flags=re.I).strip()
    cleaned = re.sub(r"\s+and show again$", "", cleaned,
                     flags=re.I).strip()
    if not cleaned or cleaned.lower() in _MONTHS:
        return None
    prev_tables = _prev_tables(prev, catalog) or list(catalog.tables)
    # 1. profiled distinct value (canonical spelling from the data)
    grounded = _ground_value(cleaned, prev, catalog, tenant_id)
    if grounded:
        value, table_name, column_name = grounded
        table = catalog.table(table_name)
        column = next((c for c in table.columns
                       if c.name == column_name), None) if table else None
        if column is not None:
            return value, table_name, column
    words = cleaned.split()
    if len(words) < 2:
        return None  # ungrounded bare value: ambiguous, clarify
    # 2. <value...> <column phrase>  ("retail segment", "1 vendor" no)
    # 3. <column phrase> <value...>  ("vendor 1", "segment retail")
    for split in range(1, len(words)):
        for value_words, col_words in ((words[:split], words[split:]),
                                       (words[split:], words[:split])):
            hit = _match_column(" ".join(col_words), prev_tables)
            if hit and hit[1].name.replace("_", " ") == \
                    " ".join(col_words).lower() or \
                    hit and len(col_words) == 1:
                table_name, column = hit
                value = " ".join(value_words)
                if value.lower() in _AGG_WORDS or value.lower() in (
                        "chart", "table", "filter"):
                    continue
                if re.search(r"\b(show|total|average|count|sum|by|per|"
                             r"how|what|compare|list|top|orders?|"
                             r"revenue)\b", value, re.I) and \
                        not _ground_value(value, prev, catalog,
                                          tenant_id):
                    continue  # complete question, not a value
                return value, table_name, column
    return None


def _filter_segment_column(segment: str, prev: dict, catalog,
                           tenant_id: str = ""):
    """Column an existing follow-up filter segment refers to, if any."""
    if re.match(r"(only|just|exclude|excluding|without)\b", segment, re.I):
        hit = _resolve_value_filter(segment, prev, catalog, tenant_id)
        return hit[2].name if hit else ""
    return ""


def _canonical_followup(question, kind, prev, prev_q, catalog,
                        tenant_id=""):
    """Self-contained rewritten question for transform kinds, preserving
    every prior segment except the slot being replaced. None = not a
    transform this layer owns (caller falls through)."""
    base, segments, chart = _segments(prev_q)
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    if kind in ("constraint", "value_only"):
        hit = _resolve_value_filter(question, prev, catalog, tenant_id)
        if not hit:
            return None
        value, _table, column = hit
        segments = [s for s in segments
                    if _filter_segment_column(s, prev, catalog,
                                              tenant_id) != column.name]
        _verb = "exclude" if re.search(
            r"\b(exclude|excluding|without)\b",
            normalise_sentence_followup(question), re.I) else "only"
        segments.append(
            f"{_verb} {value} {column.name.replace('_', ' ')}")
        return _join_segments(base, segments, chart)
    if kind == "remove_filters":
        target = _remove_filter_column(question, prev, catalog)
        if target:
            segments = [s for s in segments
                        if _filter_segment_column(s, prev, catalog,
                                                  tenant_id) != target]
            base = re.sub(r"\s+only\s+[^—]+$", "", base, flags=re.I) \
                if target in base.lower() else base
        else:
            segments = [s for s in segments if not re.match(
                r"(only|just|exclude|excluding|without)\b", s, re.I)]
            base = _strip_filters(base)
        return _join_segments(base, segments, chart)
    if kind == "sort":
        direction = "descending" if re.search(r"\b(desc|descending)\b", low) \
            else "ascending"
        if "reverse" in low or "flip" in low:
            direction = "descending" if any(
                "sort ascending" in s for s in segments) else "ascending"
        segments = [s for s in segments
                    if not s.startswith("sort ")]
        segments.append(f"sort {direction}")
        return _join_segments(base, segments, chart)
    if kind == "aggregate_switch":
        target = next((w for w in ("total", "sum", "average", "avg",
                                   "count") if re.search(rf"\b{w}\b", low)),
                      "")
        if not target:
            return None
        word = "sum" if target in ("total", "sum") else target
        # replace the main aggregate word, never a column phrase such as
        # "total amount" when switching away from total
        new_base, n = re.subn(r"\b(average|avg)\b", word, base, count=1,
                              flags=re.I) if word == "sum" else (base, 0)
        if word != "sum":
            new_base, n = re.subn(
                r"\b(sum|total)\b(?!\s+(amount|price|value|quantity)\b)",
                word, base, count=1, flags=re.I)
        if n:
            return _join_segments(new_base, segments, chart)
        segments = [s for s in segments if "instead of" not in s]
        segments.append(f"{target} instead of "
                        f"{'average' if word == 'sum' else 'total'}")
        return _join_segments(base, segments, chart)
    if kind == "add_measure":
        hit = _resolve_add_measure(question, prev, catalog)
        if not hit:
            return None
        agg, _table, column = hit
        agg_word = {"AVG": "average", "SUM": "total", "COUNT": "count",
                    "MAX": "maximum", "MIN": "minimum"}[agg]
        seg = f"also show {agg_word} {column.name.replace('_', ' ')}"
        segments = [s for s in segments if s != seg]
        segments.append(seg)
        return _join_segments(base, segments, chart)
    if kind == "granularity":
        gran = next((_GRAN_WORDS[w] for w in _GRAN_WORDS
                     if re.search(rf"\b{w}\b", low)), "")
        if not gran:
            return None
        word = {"day": "daily", "week": "weekly", "month": "monthly",
                "quarter": "quarterly", "year": "yearly"}[gran]
        new_base, n = re.subn(
            r"\b(daily|weekly|monthly|quarterly|yearly)\b", word, base,
            count=1, flags=re.I)
        if not n:
            new_base, n = re.subn(
                r"\bby (day|week|month|quarter|year)\b", f"by {gran}",
                base, count=1, flags=re.I)
        segments = [s for s in segments
                    if not re.fullmatch(
                        r"(daily|weekly|monthly|quarterly|yearly) instead",
                        s)]
        if n:
            return _join_segments(new_base, segments, chart)
        segments.append(f"{word} instead")
        return _join_segments(base, segments, chart)
    if kind in ("dimension", "breakdown"):
        return _dimension_canonical(question, kind, prev, prev_q,
                                    catalog, tenant_id)
    if kind == "month_filter":
        m = re.search(r"\b(" + "|".join(sorted(_MONTHS, key=len,
                                               reverse=True)) + r")\b", low)
        if not m:
            return None
        month_name = next(name for name, num in _MONTHS.items()
                          if num == _MONTHS[m.group(1)] and len(name) > 3)
        year = re.search(r"\b(20\d{2})\b", low)
        segments = [s for s in segments if not re.fullmatch(
            r"only \w+( \d{4})?", s) or _month_of_segment(s) is None]
        segments.append(f"only {month_name.capitalize()}"
                        + (f" {year.group(1)}" if year else ""))
        return _join_segments(base, segments, chart)
    return None


def _month_of_segment(segment: str):
    m = re.fullmatch(r"only (\w+)( \d{4})?", segment.strip(), re.I)
    return _MONTHS.get(m.group(1).lower()) if m else None


def _remove_filter_column(question, prev, catalog):
    """Column named in 'remove <column> filter', or '' for all filters."""
    if catalog is None:
        return ""
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    m = re.match(r"(?:remove|clear|drop|without)\s+(?:the\s+)?"
                 r"(.+?)\s+filters?$", low)
    if not m:
        m = re.match(r"(?:remove|clear|drop)\s+(?:the\s+)?filter\s+"
                     r"(?:on|for)\s+(.+)$", low)
    if not m or m.group(1) in ("all", ""):
        return ""
    hit = _match_column(m.group(1), _prev_tables(prev, catalog)
                        or list(catalog.tables))
    return hit[1].name if hit else ""


def _resolve_add_measure(question, prev, catalog):
    """(agg, table, column) for 'add average fare' & friends, or None.
    This is a read-only measure addition, never a mutation."""
    if catalog is None:
        return None
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    phrase = re.sub(r"^(add|include|also show|show also|also add)\s+",
                    "", low)
    phrase = re.sub(r"^(the|a|an)\s+", "", phrase)
    agg = ""
    m = re.match(r"(average|avg|mean|total|sum|count|maximum|max|"
                 r"minimum|min)\s+(?:of\s+)?(.+)$", phrase)
    if m:
        agg, phrase = _AGG_WORDS[m.group(1)], m.group(2).strip()
    prev_tables = _prev_tables(prev, catalog)
    hit = _match_column(phrase, prev_tables) if prev_tables else None
    if hit is None:
        hit = _match_column(phrase, list(catalog.tables))
    if hit is None:
        return None
    table_name, column = hit
    if not agg:
        numeric = any(t in (column.data_type or "").lower() for t in
                      ("int", "real", "float", "double", "decimal",
                       "numeric", "number"))
        agg = "SUM" if numeric else "COUNT"
    return agg, table_name, column


# --- SQL clause surgery (top-level, quote/paren aware) ---------------------
_CLAUSES = ("from", "where", "group by", "having", "order by", "limit")


def _clause_positions(sql: str) -> dict:
    positions, depth, quote, i = {}, 0, "", 0
    low = sql.lower()
    while i < len(sql):
        ch = sql[i]
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and (ch.isalpha() or ch == "_"):
            for clause in _CLAUSES:
                if low.startswith(clause, i) and (
                        i == 0 or not (low[i - 1].isalnum()
                                       or low[i - 1] == "_")):
                    end = i + len(clause)
                    if end >= len(low) or not (low[end].isalnum()
                                               or low[end] == "_"):
                        positions.setdefault(clause, i)
            while i < len(sql) and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            continue
        i += 1
    return positions


def _insert_before_clauses(sql: str, text: str, clauses) -> str:
    positions = _clause_positions(sql)
    cuts = [positions[c] for c in clauses if c in positions]
    if not cuts:
        return sql.rstrip().rstrip(";") + text
    cut = min(cuts)
    return sql[:cut].rstrip() + text + " " + sql[cut:].lstrip()


def _split_top_level_and(text: str) -> list:
    parts, depth, quote, start, i = [], 0, "", 0, 0
    low = text.lower()
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and low.startswith(" and ", i):
            parts.append(text[start:i].strip())
            i += 5
            start = i
            continue
        i += 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _where_span(sql: str):
    positions = _clause_positions(sql)
    if "where" not in positions:
        return None
    start = positions["where"] + len("where")
    ends = [positions[c] for c in ("group by", "having", "order by",
                                   "limit") if c in positions
            and positions[c] > positions["where"]]
    return start, min(ends) if ends else len(sql)


def _remove_where(sql: str, column: str = "") -> str:
    span = _where_span(sql)
    if span is None:
        return sql
    start, end = span
    conditions = _split_top_level_and(sql[start:end].strip())
    if column:
        conditions = [c for c in conditions if not re.search(
            r"\b" + re.escape(column) + r"\b", c, re.I)]
    else:
        conditions = []
    head = sql[:start - len("where")].rstrip()
    tail = sql[end:].strip()
    middle = (" WHERE " + " AND ".join(conditions)) if conditions else ""
    return (head + middle + ((" " + tail) if tail else "")).strip()


def _add_where(sql: str, condition: str, replace_column: str = "") -> str:
    if replace_column:
        sql = _remove_where(sql, replace_column)
    span = _where_span(sql)
    if span is not None:
        start, end = span
        existing = sql[start:end].strip()
        return (sql[:start] + f" {existing} AND {condition} "
                + sql[end:].lstrip()).strip()
    return _insert_before_clauses(
        sql, f" WHERE {condition}",
        ("group by", "having", "order by", "limit"))


def _set_limit(sql: str, limit: int) -> str:
    if re.search(r"\blimit\s+\d+", sql, re.I):
        return re.sub(r"\blimit\s+\d+", f"LIMIT {limit}", sql, count=1,
                      flags=re.I)
    return sql.rstrip().rstrip(";") + f" LIMIT {limit}"


def _set_sort(sql: str, direction: str, wrap: bool = True) -> str:
    positions = _clause_positions(sql)
    word = "DESC" if direction == "desc" else "ASC"
    if wrap and "order by" in positions and "limit" in positions:
        # "top 5 ... " then "sort ascending": the LIMIT selected the
        # top rows under the old order; flipping the inner ORDER BY
        # would select the smallest rows instead.  Wrap: inner query
        # keeps selection, outer query re-sorts for display.
        start = positions["order by"] + len("order by")
        clause = sql[start:positions["limit"]].strip()
        first = clause.partition(",")[0].strip()
        current = "desc" if re.search(r"\bdesc$", first, re.I) else "asc"
        if current != direction:
            key = re.sub(r"\s+(asc|desc)$", "", first, flags=re.I)
            # outer key must be a plain output column/alias
            key = key.split(".")[-1].strip('"`[] ')
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                inner = sql.rstrip().rstrip(";")
                return (f"SELECT * FROM ({inner}) AS ranked "
                        f"ORDER BY {key} {word}")
    if "order by" in positions:
        start = positions["order by"] + len("order by")
        end = positions.get("limit", len(sql))
        clause = sql[start:end].strip()
        first, _, rest = clause.partition(",")
        first = re.sub(r"\s+(asc|desc)$", "", first.strip(), flags=re.I)
        new_clause = f" {first} {word}" + (f",{rest}" if rest else " ")
        return (sql[:start] + new_clause + sql[end:]).strip()
    aliases = re.findall(r"\bas\s+(\w+)", sql, re.I)
    key = aliases[-1] if aliases else "1"
    return _insert_before_clauses(sql, f" ORDER BY {key} {word}",
                                  ("limit",))


def _date_column(prev: dict, catalog):
    """Date/time column of the previous turn (period expr first)."""
    if catalog is None:
        return None
    sql = prev.get("sql") or ""
    tables = _prev_tables(prev, catalog)
    candidates = []
    for table in tables:
        for col in table.columns:
            name, dtype = col.name.lower(), (col.data_type or "").lower()
            if any(t in dtype for t in ("date", "time", "timestamp")) or \
                    name.endswith(("_date", "_ts", "_time", "_at")) or \
                    name in ("date", "timestamp", "datetime"):
                candidates.append((table.name, col))
    for table_name, col in candidates:
        if re.search(r"\b" + re.escape(col.name) + r"\b", sql, re.I):
            return table_name, col
    return candidates[0] if candidates else None


def _bucket_expr(column: str, granularity: str, dialect: str = "") -> str:
    dialect = (dialect or "").lower()
    if dialect in ("mysql", "mariadb"):
        return {"month": f"DATE_FORMAT({column}, '%Y-%m')",
                "week": f"DATE_FORMAT({column}, '%Y-%u')",
                "day": f"DATE({column})",
                "year": f"DATE_FORMAT({column}, '%Y')",
                "quarter": f"CONCAT(YEAR({column}), '-Q', "
                           f"QUARTER({column}))",
                "hour": f"DATE_FORMAT({column}, '%Y-%m-%d %H')"
                }[granularity]
    if dialect in ("postgres", "postgresql", "ocient", "duckdb",
                   "redshift", "snowflake", "bigquery"):
        return f"DATE_TRUNC('{granularity}', {column})"
    if dialect in ("sqlserver", "mssql"):
        return f"DATETRUNC({granularity}, {column})"
    return {"day": f"substr(CAST({column} AS TEXT), 1, 10)",
            "week": f"date({column}, 'weekday 0', '-6 days')",
            "month": f"substr(CAST({column} AS TEXT), 1, 7)",
            "quarter": f"substr(CAST({column} AS TEXT), 1, 4) || '-Q' || "
                       f"CAST((CAST(substr(CAST({column} AS TEXT), 6, 2) "
                       f"AS INTEGER) - 1) / 3 + 1 AS TEXT)",
            "year": f"substr(CAST({column} AS TEXT), 1, 4)",
            "hour": f"substr(CAST({column} AS TEXT), 1, 13)"}[granularity]


def _month_condition(column: str, month: int, dialect: str = "") -> str:
    dialect = (dialect or "").lower()
    if dialect in ("mysql", "mariadb", "sqlserver", "mssql"):
        return f"MONTH({column}) = {month}"
    if dialect in ("postgres", "postgresql", "ocient", "duckdb",
                   "redshift", "snowflake", "bigquery"):
        return f"EXTRACT(MONTH FROM {column}) = {month}"
    return f"substr(CAST({column} AS TEXT), 6, 2) = '{month:02d}'"


def _period_expr(sql: str, column: str):
    """Exact period-bucket expression wrapping ``column`` in the SQL."""
    for m in re.finditer(r"\b(substr|date_trunc|strftime|date_format|"
                         r"datetrunc|date|cast|trunc)\s*\(", sql, re.I):
        depth, quote, i = 0, "", m.end() - 1
        while i < len(sql):
            ch = sql[i]
            if quote:
                if ch == quote:
                    quote = ""
            elif ch in ("'", '"'):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    expr = sql[m.start():i + 1]
                    if re.search(r"\b" + re.escape(column) + r"\b",
                                 expr, re.I):
                        return expr
                    break
            i += 1
    return ""


def expected_slots(question: str, catalog=None, prev: dict | None = None,
                   tenant_id: str = "") -> dict:
    """Gate slots encoded in a canonical (transformed) question's
    follow-up segments: sort, only-<month>, also-show-<measure>,
    granularity, chart. Lets the slot gate verify transforms the
    question parser cannot re-derive, across a whole chain."""
    _base, segments, chart = _segments(question or "")
    slots: dict = {}
    prev = prev or {}
    for segment in segments:
        low = segment.lower()
        if low.startswith("sort "):
            slots["sort"] = "desc" if "desc" in low else "asc"
        elif _month_of_segment(segment) is not None:
            month = _month_of_segment(segment)
            date_hit = _date_column(prev, catalog) if catalog else None
            filt = {"table": date_hit[0] if date_hit else "",
                    "column": date_hit[1].name if date_hit else "",
                    "op": "month_eq", "value": month}
            if filt["column"]:
                slots.setdefault("filters", []).append(filt)
            slots["time_range"] = {"kind": "month", "month": month,
                                   "column": filt["column"]}
        elif low.startswith("also show "):
            hit = _resolve_add_measure("add " + segment[len("also show "):],
                                       prev, catalog)
            if hit:
                agg, table_name, column = hit
                slots.setdefault("measures", []).append(
                    {"agg": agg, "column": column.name,
                     "table": table_name})
        elif re.fullmatch(r"(daily|weekly|monthly|quarterly|yearly) "
                          r"instead", low):
            slots["granularity"] = _GRAN_WORDS[low.split()[0]]
    if chart:
        m = re.search(r"give as (\w+) chart", chart)
        if m:
            slots["chart"] = "pie" if m.group(1) in ("pie", "donut") \
                else m.group(1)
    return slots


def _unwrap_ranked(sql: str):
    """(inner_sql, outer_order) for SELECT * FROM (...) AS ranked
    ORDER BY key dir display wrappers, else None.  Clause surgery
    (remove filter, regroup, value replace) must run on the inner
    query: top-level WHERE/GROUP BY do not exist in the wrapper."""
    m = re.match(r"\s*SELECT\s+\*\s+FROM\s*\(", sql or "", re.I)
    if not m:
        return None
    depth, quote, i = 0, "", m.end() - 1
    while i < len(sql):
        ch = sql[i]
        if quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                tail = sql[i + 1:].strip().rstrip(";")
                om = re.fullmatch(
                    r"AS\s+ranked\s+ORDER\s+BY\s+"
                    r"([A-Za-z_][A-Za-z0-9_]*)\s+(ASC|DESC)",
                    tail, re.I)
                if om:
                    return sql[m.end():i].strip(), \
                        f"{om.group(1)} {om.group(2).upper()}"
                return None
        i += 1
    return None


def _rewrap_ranked(sql: str, outer_order: str) -> str:
    if not re.search(r"\blimit\s+\d+", sql, re.I):
        return sql  # no ranked selection left to preserve
    return (f"SELECT * FROM ({sql.rstrip().rstrip(';')}) AS ranked "
            f"ORDER BY {outer_order}")


def _applied_constraint(question: str, prev: dict, catalog):
    """Already-applied only/exclude/bare-value constraint in the
    anchor SQL, or None.

    Repeating an applied chip must be a no-op even when the value is
    absent from the profiled distinct-value sample (the chip label
    came from a result row, not necessarily from profiling), so the
    anchor SQL itself is the grounding source here."""
    if catalog is None or not prev:
        return None
    sql = prev.get("sql") or ""
    if not sql:
        return None
    q = re.sub(r"\s+", " ", (question or "").lower()).strip(" ?.!,")
    exclude = bool(re.match(r"(exclude|excluding|without|not)\b", q))
    phrase = re.sub(r"^(only|just|filter to|filter for|restrict to|"
                    r"limit to|show only|show just|show me only|show me|"
                    r"show|give me|give|display|exclude|excluding|"
                    r"without|not)\s+", "", q).strip()
    phrase = re.sub(r"\s+(only|alone|please|and show again)$", "",
                    phrase).strip()
    if not phrase or len(phrase.split()) > 4:
        return None
    op = "!=" if exclude else "="
    conditions = re.findall(
        r"\b(?:\w+\.)?([a-z_][a-z0-9_]*)\s*(!=|<>|=)\s*"
        r"('(?:[^']|'')*'|\"[^\"]*\"|-?\d+(?:\.\d+)?)", sql, re.I)
    for column_name, cond_op, literal in conditions:
        cond_op = "!=" if cond_op == "<>" else cond_op
        if cond_op != op:
            continue
        value = literal.strip("'\"").replace("''", "'")
        forms = {value.lower(),
                 f"{value.lower()} {column_name.replace('_', ' ')}",
                 f"{column_name.replace('_', ' ')} {value.lower()}"}
        if phrase not in forms:
            continue
        tables = _prev_tables(prev, catalog) or list(catalog.tables)
        for table in tables:
            column = next((c for c in table.columns
                           if c.name.lower() == column_name.lower()),
                          None)
            if column is not None:
                return value, table.name, column, op
        return value, "", None, op
    return None


def _repeat_followup_result(question: str, prev: dict, catalog,
                            tenant_id: str = ""):
    """Exact repeat of the immediately previous follow-up turn is an
    idempotent no-op (same SQL/result), never a fresh standalone
    question and never a second application.  'more/next' is the one
    transform whose repeat genuinely advances, so it is excluded."""
    state = prev.get("state") or {}
    if not isinstance(state, dict):
        return None
    decision = state.get("decision") or {}
    raw = str(state.get("raw_question", "")).strip()
    if not raw or decision.get("decision") != "followup":
        return None
    if re.sub(r"\s+", " ", question.lower()).strip(" ?.!,") != \
            re.sub(r"\s+", " ", raw.lower()).strip(" ?.!,"):
        return None
    kind = followup_kind(question, tenant_id) or decision.get("kind", "")
    if kind == "more":
        return None
    prev_q = (prev.get("question") or "").strip()
    prev_sql = (prev.get("sql") or "").strip()
    if not prev_q or not prev_sql:
        return None
    slots = expected_slots(prev_q, catalog, prev, tenant_id)
    state_slots = state.get("slots") or {}
    if isinstance(state_slots, dict):
        for key, value in state_slots.items():
            slots.setdefault(key, value)
    group_match = re.search(r"\bgroup by\s+(?:\w+\.)?(\w+)",
                            prev_sql, re.I)
    if group_match:
        slots.setdefault("group_columns", [group_match.group(1)])
    chart = slots.get("chart", "")
    state_chart = state.get("chart") or {}
    if not chart and isinstance(state_chart, dict):
        chart = state_chart.get("chart_type", "") or ""
    return {"kind": kind or "repeat_followup", "question": prev_q,
            "sql": prev_sql, "chart": chart, "slots": slots,
            "explanation": "That is already applied; same result."}


def transform_followup(question: str, history: list[dict], catalog=None,
                       tenant_id: str = "", dialect: str = ""):
    """Transform the previous turn's SQL for a follow-up, or None.

    Returns {kind, question (canonical, chain-preserving), sql, chart,
    slots (expected gate slots), explanation}. The previous SQL already
    carries every earlier transform, so chains accumulate: filter ->
    chart -> remove filter -> sort -> top N keeps each earlier slot
    except the one explicitly replaced/removed.
    """
    if not history or catalog is None:
        return None
    prev = history[0]
    prev_q = (prev.get("question") or "").strip()
    prev_sql = (prev.get("sql") or "").strip()
    if not prev_q or not prev_sql:
        return None
    repeat = _repeat_followup_result(question, prev, catalog, tenant_id)
    if repeat is not None:
        return repeat
    question = normalise_sentence_followup(question)
    _wrapped = _unwrap_ranked(prev_sql)
    if _wrapped and followup_kind(question, tenant_id) not in (
            "chart", "explain", "again", "sort"):
        _inner, _outer = _wrapped
        _hist = [{**prev, "sql": _inner}]
        _res = transform_followup(question, _hist, catalog, tenant_id,
                                  dialect)
        if _res and _res.get("sql") and not _unwrap_ranked(_res["sql"]):
            _res = {**_res, "sql": _rewrap_ranked(_res["sql"], _outer)}
        return _res
    # compound edits: "only Chennai and chart it as pie",
    # "by channel, only app" -> apply each atomic edit in order
    for _sep in (" and ", ", "):
        if _sep in question.lower():
            _parts = re.split(re.escape(_sep), question, flags=re.I)
            _kinds = [followup_kind(_p, tenant_id) for _p in _parts]
            if len(_parts) == 2 and all(_kinds) and not all(
                    k in ("constraint", "value_only") for k in _kinds):
                _first = transform_followup(_parts[0], history, catalog,
                                            tenant_id, dialect)
                if _first:
                    _hist = [{"question": _first["question"],
                              "sql": _first["sql"],
                              "answer": prev.get("answer", "")}]
                    _second = transform_followup(
                        _parts[1], _hist, catalog, tenant_id, dialect)
                    if _second:
                        _second["explanation"] = (
                            _first["explanation"] + " " +
                            _second["explanation"])
                        return _second
                break
    kind = followup_kind(question, tenant_id)
    if not kind and (_resolve_value_filter(question, prev, catalog,
                                           tenant_id)
                     or _applied_constraint(question, prev, catalog)):
        kind = "value_only"  # bare grounded/applied value
    if not kind and len(question.split()) <= 3:
        _hit = _match_column(question, _prev_tables(prev, catalog)
                             or list(catalog.tables))
        if _hit:
            kind = "dimension"  # bare column word switches grouping
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    canonical = _canonical_followup(question, kind, prev, prev_q,
                                    catalog, tenant_id)
    slots = expected_slots(canonical or prev_q, catalog, prev, tenant_id)
    # carry the previous grouping as an explicit slot: the canonical
    # question may still name the old dimension noun ("top 5 cities
    # ... by segment") and the parser can misread it as the grouping
    group_match = re.search(r"\bgroup by\s+(?:\w+\.)?(\w+)",
                            prev_sql, re.I)
    if group_match and any(c.name == group_match.group(1)
                           for t in catalog.tables for c in t.columns):
        slots.setdefault("group_columns", [group_match.group(1)])
    sql, chart = prev_sql, slots.get("chart", "")

    def done(new_sql, explanation, extra_slots=None):
        merged = {**slots, **(extra_slots or {})}
        return {"kind": kind, "question": canonical or prev_q,
                "sql": new_sql, "chart": chart, "slots": merged,
                "explanation": explanation}

    if kind in ("constraint", "value_only"):
        hit = _resolve_value_filter(question, prev, catalog, tenant_id)
        if not hit:
            applied = _applied_constraint(question, prev, catalog)
            if applied and applied[2] is not None:
                value, table_name, column, op = applied
                return {"kind": kind, "question": prev_q, "sql": sql,
                        "chart": chart,
                        "slots": {**slots, "filters": [
                            {"table": table_name,
                             "column": column.name, "op": op,
                             "value": value}]},
                        "explanation": "That filter is already "
                                       "applied; same result."}
            return None
        if canonical is None:
            return None
        value, table_name, column = hit
        exclude = bool(re.search(
            r"\b(exclude|excluding|without)\b",
            normalise_sentence_followup(question), re.I))
        op = "!=" if exclude else "="
        condition = f"{column.name} {op} {_literal(value, column)}"
        already = _applied_constraint(question, prev, catalog)
        return done(_add_where(sql, condition, replace_column=column.name),
                    ("That filter is already applied; same result."
                     if already else
                     f"Excluded {column.name} = {value}." if exclude
                     else f"Filtered to {column.name} = {value}."),
                    {"filters": [{"table": table_name,
                                  "column": column.name, "op": op,
                                  "value": value}]})
    if kind in ("dimension", "breakdown"):
        return _dimension_transform(question, kind, prev, prev_q, sql,
                                    catalog, tenant_id)
    if kind == "remove_filters" and canonical is not None:
        target = _remove_filter_column(question, prev, catalog)
        return done(_remove_where(sql, target),
                    "Removed the filter." if target
                    else "Removed all filters.")
    if kind == "chart":
        rewritten, _is_fu = resolve_followup(question, history,
                                             catalog=catalog,
                                             tenant_id=tenant_id)
        chart_type = next((t for t in ("pie", "bar", "line", "donut",
                                       "doughnut", "area", "scatter")
                           if re.search(rf"\b{t}\b", low)), "")
        return {"kind": kind, "question": rewritten, "sql": sql,
                "chart": "pie" if chart_type in ("donut", "doughnut")
                else chart_type,
                "slots": {**slots, "chart": chart_type},
                "explanation": "Same data, charted."}
    if kind == "sort" and canonical is not None:
        direction = slots.get("sort", "asc")
        return done(_set_sort(sql, direction),
                    f"Sorted {direction}ending.")
    if kind == "top_n":
        m = re.search(r"(top|bottom|first|last|limit)(?:\s+to)?\s+(\d+)",
                      low)
        if not m:
            return None
        limit = int(m.group(2))
        rewritten, _is_fu = resolve_followup(question, history,
                                             catalog=catalog,
                                             tenant_id=tenant_id)
        # bottom/last rank ascending, top/first descending — unless an
        # earlier explicit sort segment is being preserved in the chain
        prior_slots = {**slots,
                       **expected_slots(rewritten, catalog, prev,
                                        tenant_id)}
        new_sql = _set_limit(sql, limit)
        if "sort" not in prior_slots:
            direction = "asc" if m.group(1) in ("bottom", "last") \
                else "desc"
            new_sql = _set_sort(new_sql, direction, wrap=False)
            prior_slots = {**prior_slots, "sort": direction}
        return {"kind": kind, "question": rewritten,
                "sql": new_sql, "chart": chart,
                "slots": {**prior_slots, "limit": limit},
                "explanation": f"Limited to {limit} rows."}
    if kind == "aggregate_switch" and canonical is not None:
        target_word = next((w for w in ("total", "sum", "average", "avg",
                                        "count")
                            if re.search(rf"\b{w}\b", low)), "")
        target_agg = _AGG_WORDS.get(target_word, "")
        m = re.search(r"\b(SUM|AVG|COUNT|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?"
                      r"((?:\w+\.)?\w+|\*)", sql, re.I)
        if not target_agg or not m:
            return None
        if m.group(2) == "*" and target_agg != "COUNT":
            return None  # AVG(*)/SUM(*) invalid: no measure to switch
        column = m.group(2).split(".")[-1]
        new_sql = (sql[:m.start()] + f"{target_agg}({m.group(2)}"
                   + sql[m.end():])
        alias = {"SUM": "total", "AVG": "average", "COUNT": "count"}
        old_alias = alias.get(m.group(1).upper())
        if old_alias and target_agg in alias:
            new_sql = re.sub(r"\b" + old_alias + r"\b",
                             alias[target_agg], new_sql, flags=re.I)
            # prefixed aliases: avg_total_amount -> sum_total_amount
            new_sql = re.sub(r"\b" + m.group(1).lower() + r"_",
                             target_agg.lower() + "_", new_sql,
                             flags=re.I)
        measure = {"agg": target_agg,
                   "column": "" if column == "*" else column}
        return done(new_sql, f"Switched to {target_agg.lower()}.",
                    {"measures": [measure]})
    if kind == "add_measure" and canonical is not None:
        hit = _resolve_add_measure(question, prev, catalog)
        if not hit:
            return None
        agg, table_name, column = hit
        prev_tables = {t.name for t in _prev_tables(prev, catalog)}
        join_sql = ""
        if table_name not in prev_tables:
            join = next((j for j in (catalog.joins or [])
                         if {j.left_table, j.right_table}
                         & prev_tables
                         and table_name in (j.left_table, j.right_table)),
                        None)
            if join is None:
                return None  # no join path: clarify, never invent one
            join_sql = (f" JOIN {table_name} ON {join.left_table}."
                        f"{join.left_column} = {join.right_table}."
                        f"{join.right_column}")
        alias = f"{agg.lower()}_{column.name}"
        if re.search(r"\b" + agg + r"\s*\(\s*(?:\w+\.)?"
                     + re.escape(column.name) + r"\b", sql, re.I):
            return done(sql, "That measure is already shown.",
                        {"measures": [{"agg": agg, "column": column.name,
                                       "table": table_name}]})
        if re.search(r"\bas\s+" + re.escape(alias) + r"\b", sql, re.I):
            alias += "_added"  # alias taken by a different aggregate
        qualified = column.name if table_name in prev_tables else \
            f"{table_name}.{column.name}"
        new_sql = _insert_before_clauses(
            sql, f", {agg}({qualified}) AS {alias}", ("from",))
        if join_sql:
            new_sql = _insert_before_clauses(
                new_sql, join_sql,
                ("where", "group by", "having", "order by", "limit"))
        return done(new_sql, f"Added {agg}({column.name}).",
                    {"measures": [{"agg": agg, "column": column.name,
                                   "table": table_name}],
                     "tables": [table_name]})
    if kind == "granularity" and canonical is not None:
        gran = next((_GRAN_WORDS[w] for w in _GRAN_WORDS
                     if re.search(rf"\b{w}\b", low)), "")
        date_hit = _date_column(prev, catalog)
        if not gran or not date_hit:
            return None
        _table, column = date_hit
        expr = _period_expr(sql, column.name)
        if expr:
            new_sql = sql.replace(expr, _bucket_expr(column.name, gran,
                                                     dialect))
        elif "group by" not in sql.lower():
            # bare aggregate -> add the time bucket as the dimension
            bucket = _bucket_expr(column.name, gran, dialect)
            new_sql = re.sub(r"^(\s*SELECT\s+)",
                             r"\g<1>" + f"{bucket} AS period, ",
                             sql, count=1, flags=re.I)
            new_sql = _insert_before_clauses(
                new_sql, f" GROUP BY {bucket}",
                ("having", "order by", "limit"))
        else:
            return None  # grouped non-temporally: re-derive
        return done(new_sql, f"Switched to {gran}ly granularity."
                    if gran != "day" else "Switched to daily granularity.",
                    {"granularity": gran})
    if kind == "month_filter" and canonical is not None:
        month = next((_MONTHS[w] for w in sorted(_MONTHS, key=len,
                                                 reverse=True)
                      if re.search(rf"\b{w}\b", low)), None)
        date_hit = _date_column(prev, catalog)
        if month is None or not date_hit:
            return None
        table_name, column = date_hit
        condition = _month_condition(column.name, month, dialect)
        # replace an existing month filter on the same column
        span = _where_span(sql)
        if span is not None:
            conditions = _split_top_level_and(
                sql[span[0]:span[1]].strip())
            kept = [c for c in conditions if not (
                column.name.lower() in c.lower()
                and re.search(r"month|substr|strftime|extract", c, re.I)
                and "=" in c and "group" not in c.lower())]
            sql = _remove_where(sql)
            for kept_condition in kept:
                sql = _add_where(sql, kept_condition)
        return done(_add_where(sql, condition),
                    f"Filtered to month {month}.",
                    {"filters": [{"table": table_name,
                                  "column": column.name, "op": "month_eq",
                                  "value": month}],
                     "time_range": {"kind": "month", "month": month,
                                    "column": column.name}})
    return None


def _resolve_dimension(question, kind, prev, catalog, tenant_id=""):
    """(table, column) for a dimension-switch / breakdown follow-up."""
    if catalog is None:
        return None
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    phrase = ""
    m = re.match(r"(?:what about|how about|by|split by|group by|"
                 r"break (?:this|it) down by|breakdown by|"
                 r"show counts by|counts by)\s+(.+)$", low)
    if not m:
        m = re.search(r"break (?:this|it|the previous result) down by"
                      r"\s+(.+)$", low)
    if m:
        phrase = m.group(1).strip()
    elif kind in ("dimension", "breakdown") and len(low.split()) <= 3:
        # bare dimension word(s): "channel" — only on exact column
        # phrase, else generic breakdown ("details", "drill down")
        _exact = any(low == c.name.replace("_", " ")
                     for t in catalog.tables for c in t.columns)
        phrase = low if _exact else ""
    cfg = _followup_cfg(tenant_id)
    if not phrase or phrase in (cfg.get("generic_dimension_words") or []):
        phrase = _generic_dimension(prev, catalog, cfg)
    if not phrase:
        return None
    prev_tables = _prev_tables(prev, catalog)
    hit = _match_column(phrase, prev_tables) if prev_tables else None
    return hit or _match_column(phrase, list(catalog.tables))


def _dimension_canonical(question, kind, prev, prev_q, catalog,
                         tenant_id=""):
    hit = _resolve_dimension(question, kind, prev, catalog, tenant_id)
    if not hit:
        return None
    _table, column = hit
    base, segments, chart = _segments(prev_q)
    new_phrase = column.name.replace("_", " ")
    old = _prev_dimension(prev)
    replaced = False
    if old:
        for old_phrase in (old.replace("_", " "), old):
            new_base, n = re.subn(r"\bby\s+" + re.escape(old_phrase) + r"\b",
                                  f"by {new_phrase}", base, count=1,
                                  flags=re.I)
            if n:
                base, replaced = new_base, True
                break
    if not replaced and not re.search(r"\bby\s+" + re.escape(new_phrase)
                                      + r"\b", base, re.I):
        base = f"{base} by {new_phrase}"
    return _join_segments(base, segments, chart)


def _dimension_transform(question, kind, prev, prev_q, prev_sql, catalog,
                         tenant_id=""):
    # "by month/week/..." is a granularity switch, not a dimension column
    low = re.sub(r"\s+", " ", question.lower()).strip(" ?.!,")
    gran_match = re.fullmatch(
        r"(?:by|split by|group by)\s+(day|week|month|quarter|year)", low)
    if gran_match:
        gran = gran_match.group(1)
        date_hit = _date_column(prev, catalog)
        if not date_hit:
            return None
        _table, column = date_hit
        expr = _period_expr(prev_sql, column.name)
        if expr:
            sql = prev_sql.replace(
                expr, _bucket_expr(column.name, gran))
        else:
            bucket = _bucket_expr(column.name, gran)
            sql = re.sub(r"^(\s*SELECT\s+)",
                         r"\g<1>" + f"{bucket} AS period, ",
                         prev_sql, count=1, flags=re.I)
            sql = _insert_before_clauses(
                sql, f" GROUP BY {bucket}",
                ("having", "order by", "limit"))
        base, segments, chart = _segments(prev_q)
        word = {"day": "daily", "week": "weekly", "month": "monthly",
                "quarter": "quarterly", "year": "yearly"}[gran]
        if not re.search(r"\b" + word + r"\b", base, re.I):
            base = f"{base} {word}"
        canonical = _join_segments(base, segments, chart)
        return {"kind": kind, "question": canonical, "sql": sql,
                "chart": "",
                "slots": {**expected_slots(canonical, catalog, prev,
                                           tenant_id),
                          "granularity": gran},
                "explanation": f"Grouped by {gran}."}
    hit = _resolve_dimension(question, kind, prev, catalog, tenant_id)
    canonical = _dimension_canonical(question, kind, prev, prev_q,
                                     catalog, tenant_id)
    if not hit or canonical is None:
        return None
    table_name, column = hit
    prev_tables = {t.name for t in _prev_tables(prev, catalog)}
    join_sql = ""
    if table_name not in prev_tables:
        join = next((j for j in (catalog.joins or [])
                     if {j.left_table, j.right_table} & prev_tables
                     and table_name in (j.left_table, j.right_table)),
                    None)
        if join is None:
            return None
        join_sql = (f" JOIN {table_name} ON {join.left_table}."
                    f"{join.left_column} = {join.right_table}."
                    f"{join.right_column}")
    qualified = column.name if table_name in prev_tables else \
        f"{table_name}.{column.name}"
    sql = prev_sql
    positions = _clause_positions(sql)
    if "group by" in positions:
        start = positions["group by"] + len("group by")
        ends = [positions[c] for c in ("having", "order by", "limit")
                if c in positions and positions[c] > positions["group by"]]
        end = min(ends) if ends else len(sql)
        group_clause = sql[start:end].strip()
        first_key = group_clause.split(",")[0].strip()
        rest = group_clause[len(first_key):]
        # replace the old dimension in the select list (item before FROM)
        from_pos = _clause_positions(sql).get("from", len(sql))
        select_part, tail = sql[:from_pos], sql[from_pos:]
        old_col = re.search(r"(\w+)$", first_key)
        replaced = False
        if old_col:
            pattern = (r"(?:\w+\.)?" + re.escape(old_col.group(1))
                       + r"(?:\s+AS\s+\w+)?(?=\s*,|\s*$)")
            select_part, n = re.subn(
                pattern, f"{qualified} AS {column.name}",
                select_part, count=1, flags=re.I)
            replaced = bool(n)
        if not replaced:
            # temporal/other bucket: swap the whole first select item
            select_part = re.sub(r"^(\s*SELECT\s+)(?:DISTINCT\s+)?"
                                 r".+?(?=,)", r"\g<1>" + qualified
                                 + f" AS {column.name}",
                                 select_part, count=1, flags=re.I | re.S)
        sql = select_part + tail
        positions = _clause_positions(sql)
        start = positions["group by"] + len("group by")
        ends = [positions[c] for c in ("having", "order by", "limit")
                if c in positions and positions[c] > positions["group by"]]
        end = min(ends) if ends else len(sql)
        sql = (sql[:start] + f" {qualified}{rest} "
               + sql[end:].lstrip()).strip()
    else:
        sql = _insert_before_clauses(
            sql, f", {qualified} AS {column.name}", ("from",)) \
            if False else re.sub(r"^(\s*SELECT\s+)",
                                 r"\g<1>" + f"{qualified} AS "
                                 f"{column.name}, ", sql, count=1,
                                 flags=re.I)
        sql = _insert_before_clauses(sql, f" GROUP BY {qualified}",
                                     ("having", "order by", "limit"))
    if join_sql:
        sql = _insert_before_clauses(
            sql, join_sql,
            ("where", "group by", "having", "order by", "limit"))
    slots = {**expected_slots(canonical, catalog, prev, tenant_id),
             "group_columns": [column.name], "tables": [table_name]}
    return {"kind": kind, "question": canonical, "sql": sql, "chart": "",
            "slots": slots,
            "explanation": f"Grouped by {column.name} instead."}


# ---------------------------------------------------------------------------
# Conversation decision: follow-up (inherit slots) vs new question (reset)
# ---------------------------------------------------------------------------
_RESET = re.compile(
    r"^\s*(new question|forget (that|it|the previous)|start over|reset|clear( the)? (chat|context|conversation)\b|clear(?=\s*$)|start fresh|"
    r"ignore (that|the previous)|unrelated|separately|different question)"
    r"\b[:,-]?\s*", re.I)
_ANAPHORA = re.compile(
    r"\b(it|that|this|those|these|them|same|previous|above|earlier|"
    r"instead|also|now)\b", re.I)


def normalise_sentence_followup(question: str) -> str:
    """Sentence follow-up -> canonical short transform form.

    "Can you show that only for retail please?" -> "only retail";
    "What if we exclude Mumbai?" -> "exclude Mumbai";
    "Please break the previous result down by segment" ->
    "break down by segment".  Standalone questions pass through
    unchanged (only polite wrappers are stripped when a transform
    cue is present)."""
    q = re.sub(r"\s+", " ", (question or "")).strip(" ?.!,\t")
    low = q.lower()
    # compound edit ("only X and chart it"): leave for the splitter
    for _sep in (" and ", ", "):
        if _sep in low:
            _parts = re.split(re.escape(_sep), q, flags=re.I)
            _kinds = [followup_kind(_p) for _p in _parts]
            if len(_parts) == 2 and all(_kinds) and not all(
                    k in ("constraint", "value_only") for k in _kinds):
                return q
    m = re.search(r"\b(?:break|split|group)(?:\s+(?:this|that|it|the))?"
                  r"(?:\s+(?:previous|above|earlier))?"
                  r"(?:\s+(?:result|answer|data))?\s+down\s+by\s+(.+)$",
                  low)
    if m:
        return f"break down by {m.group(1).strip()}"
    m = re.search(r"\b(?:show|give|display|filter)(?:\s+me)?\s+"
                  r"(?:that|this|it|the same|same)?\s*only\s+"
                  r"(?:for\s+)?(.+)$", low)
    if m and _ANAPHORA.search(low):
        return f"only {m.group(1).strip()}"
    m = re.search(r"\bfor\s+(.+?)\s+only$", low)
    if m and _ANAPHORA.search(low):
        return f"only {m.group(1).strip()}"
    m = re.search(r"\bwhat if (?:we\s+)?(exclude|excluding|remove|"
                  r"only|just|filter to|add|include)\s+(.+)$", low)
    if m:
        return f"{m.group(1)} {m.group(2).strip()}"
    m = re.search(r"\b(exclude|excluding|remove)\s+(.+?)"
                  r"(?:\s+from\s+(?:that|this|it|the result))?$", low)
    if m and _ANAPHORA.search(low):
        return f"{m.group(1)} {m.group(2).strip()}"
    m = re.search(r"\badd\s+(.+?)(?:\s+to\s+(?:that|this|it))?$", low)
    if m and _ANAPHORA.search(low):
        return f"add {m.group(1).strip()}"
    m = re.search(r"\bsame\s+(?:thing|question|data|result)?\s*"
                  r"(?:but|for|with)\s+(.+)$", low)
    if m:
        return f"same but {m.group(1).strip()}"
    m = re.search(r"\bonly\s+(?:show\s+)?(?:the\s+)?"
                  r"(top|bottom|first|last)\s+(\d+)"
                  r"(?:\s+of\s+(?:those|these|them|that))?$", low)
    if m:
        return f"{m.group(1)} {m.group(2)} only"
    m = re.search(r"\b(?:chart|graph|plot)\s+(?:that|this|it)\s+"
                  r"(?:as\s+)?(?:a\s+)?(\w+)?\s*(?:chart|graph)?$", low)
    if m:
        return f"chart it as {m.group(1)}" if m.group(1) else "chart it"
    # polite wrapper around a known short transform
    stripped = re.sub(
        r"^(can|could|would) you (please )?", "", low)
    stripped = re.sub(r"^please\s+", "", stripped)
    stripped = re.sub(r"\s+please$", "", stripped)
    if stripped != low and followup_kind(stripped):
        return stripped
    return q


# Tokens that name no entity/measure by themselves: they may modify a
# grounded noun ("monthly orders by status") but never ground one
# ("monthly status" is a dimension switch, not a new question).
_GENERIC_TOKENS = {
    "id", "date", "time", "ts", "datetime", "timestamp", "name",
    "type", "status", "code", "flag", "key", "count", "total",
    "amount", "value", "values", "created", "updated", "data",
    "table", "tables", "record", "records", "info", "detail",
    "details", "main", "test", "dim", "fact", "is", "at", "on",
    "by", "per", "of", "the", "a", "an", "and", "or", "for", "in",
    "to", "from", "with", "without",
}
_GRANULARITY_WORDS = {"daily": "day", "weekly": "week",
                      "monthly": "month", "quarterly": "quarter",
                      "yearly": "year", "annual": "year",
                      "hourly": "hour"}
_MEASURE_GENERIC = {"count", "total", "volume", "number", "trend",
                    "amount", "sum", "average", "avg", "mean", "rate",
                    "share", "percent", "percentage", "active", "new",
                    "repeat", "unique", "distinct", "overall"}


def _word_tokens(text: str) -> list:
    return [_singular(tok) for tok in
            re.findall(r"[a-z][a-z0-9]*", (text or "").lower())]


def _glossary_phrases(glossary) -> list:
    phrases = []
    for term in glossary or []:
        if isinstance(term, dict):
            names = [term.get("term", "")] + list(
                term.get("synonyms") or [])
        else:
            names = [getattr(term, "term", "")] + list(
                getattr(term, "synonyms", None) or [])
        for name in names:
            tokens = tuple(_word_tokens(str(name)))
            if tokens:
                phrases.append(tokens)
    return phrases


def _catalog_vocabulary(catalog, glossary=None) -> dict:
    """Catalog-derived grounding vocabulary (no domain nouns in code).

    table_tokens: a token of a table name (taxi in nyc_yellow_taxi,
    patient in patients) — an entity noun in any word order.
    strong_tokens: table tokens, row/event nouns (first token of a
    primary-key or date column: trip_id -> trip, admission_date ->
    admission), numeric-measure tokens (fare_amount -> fare) and
    glossary terms/synonyms (revenue).  grounded_tokens additionally
    allows any column token and profiled distinct-value token as a
    modifier of a strong noun."""
    table_tokens, strong, grounded = set(), set(), set()
    phrases = set()
    if catalog is not None:
        for table in catalog.tables:
            ttokens = [t for t in _word_tokens(table.name)
                       if t not in _GENERIC_TOKENS and len(t) >= 3]
            table_tokens.update(ttokens)
            phrases.add(tuple(_word_tokens(table.name)))
            for col in table.columns:
                ctokens = [t for t in _word_tokens(col.name)
                           if len(t) >= 3]
                phrases.add(tuple(_word_tokens(col.name)))
                grounded.update(t for t in ctokens
                                if t not in _GENERIC_TOKENS)
                if not ctokens:
                    continue
                head = ctokens[0]
                dtype = (col.data_type or "").lower()
                numeric = any(t in dtype for t in (
                    "int", "real", "float", "double", "decimal",
                    "numeric", "number"))
                temporal = any(t in dtype for t in
                               ("date", "time", "timestamp")) or \
                    col.name.lower().endswith(
                        ("_date", "_ts", "_time", "_at"))
                if head not in _GENERIC_TOKENS and (
                        col.is_primary_key or numeric or temporal):
                    strong.add(head)
                for value in col.distinct_values or []:
                    grounded.update(_word_tokens(str(value)))
    strong.update(table_tokens)
    grounded.update(table_tokens)
    for phrase in _glossary_phrases(glossary):
        phrases.add(phrase)
        grounded.update(phrase)
        if len(phrase) == 1 and phrase[0] not in _GENERIC_TOKENS:
            strong.add(phrase[0])
    return {"table_tokens": table_tokens, "strong": strong,
            "grounded": grounded, "phrases": phrases}


def _granularity_of(question: str) -> str:
    bare = re.sub(r"\s+", " ", (question or "").lower()).strip(" ?.!,")
    for word, gran in _GRANULARITY_WORDS.items():
        if re.search(rf"\b{word}\b", bare):
            return gran
    m = re.search(r"\b(?:by|per)\s+(day|week|month|quarter|year|hour)\b",
                  bare)
    return m.group(1) if m else ""


def _granularity_entity_question(question: str, catalog,
                                 glossary=None) -> bool:
    """Short complete entity+granularity question in any word order:
    "monthly taxi trips", "taxi trips monthly", "orders weekly",
    "revenue monthly", "monthly orders by status" are NEW questions
    even after an unrelated anchor.  Every content token must ground
    in the catalog/glossary (unknown modifier -> clarify, never
    guess) and at least one must be a strong entity/measure noun."""
    if catalog is None:
        return False
    bare = re.sub(r"\s+", " ", (question or "").lower()).strip(" ?.!,")
    if not bare or len(bare.split()) > 8:
        return False
    if re.search(r"\b(instead|it|that|this|those|these|them|same|"
                 r"previous|above|earlier)\b", bare):
        return False
    if re.match(r"(only|just|exclude|excluding|without|remove|chart|"
                r"sort|top|bottom|break|split|group|add|compare)\b",
                bare):
        return False
    gran = _granularity_of(bare)
    if not gran:
        return False
    vocab = _catalog_vocabulary(catalog, glossary)
    tokens = _word_tokens(bare)
    content = [t for t in tokens
               if t not in _GRANULARITY_WORDS
               and t not in ("day", "week", "month", "quarter",
                             "year", "hour")
               and t not in _GENERIC_TOKENS
               and t not in ("show", "list", "give", "me", "please",
                             "how", "many", "much", "what", "is",
                             "over", "wise")]
    if not content:
        return False
    # exact catalog/glossary phrase inside the question is strong
    phrase_hit = any(
        len(phrase) >= 2 and
        any(tuple(tokens[i:i + len(phrase)]) == phrase
            for i in range(len(tokens) - len(phrase) + 1))
        for phrase in vocab["phrases"])
    strong_hit = phrase_hit or any(t in vocab["strong"]
                                   for t in content)
    if not strong_hit:
        return False
    unknown = [t for t in content
               if t not in vocab["grounded"]
               and t not in _MEASURE_GENERIC]
    return not unknown


def _catalog_mentions(question: str, catalog, glossary=None) -> int:
    if catalog is None:
        return 0
    tokens = set(_word_tokens(question))
    if not tokens:
        return 0
    hits = 0
    for table in catalog.tables:
        vocab = {t for t in _word_tokens(table.name)
                 if t not in _GENERIC_TOKENS}
        for col in table.columns:
            vocab.update(t for t in _word_tokens(col.name)
                         if t not in _GENERIC_TOKENS and len(t) >= 3)
        if tokens & vocab:
            hits += 1
    if not hits and glossary:
        phrases = _glossary_phrases(glossary)
        qtokens = _word_tokens(question)
        if any(any(tuple(qtokens[i:i + len(p)]) == p
                   for i in range(len(qtokens) - len(p) + 1))
               for p in phrases if p):
            hits = 1
    return hits


def _pending_turn(history: list[dict]):
    """Most recent turn iff it is a failed/clarified intended
    question (pending intent, no SQL).  A newer answered/reset/
    metadata turn supersedes it simply by being the head."""
    if not history:
        return None
    head = history[0]
    state = head.get("state") or {}
    if isinstance(state, dict) and state.get("pending_intent") \
            and not head.get("sql"):
        return head
    return None


def _replace_granularity(question: str, gran_word: str) -> str:
    base, segments, chart = _segments(question)
    new_base, n = re.subn(
        r"\b(daily|weekly|monthly|quarterly|yearly|annual|hourly)\b",
        gran_word, base, count=1, flags=re.I)
    if not n:
        unit = _GRANULARITY_WORDS[gran_word]
        new_base, n = re.subn(
            r"\b(by|per)\s+(day|week|month|quarter|year|hour)\b",
            rf"\g<1> {unit}", base, count=1, flags=re.I)
    if not n:
        new_base = f"{base} {gran_word}".strip()
    return _join_segments(new_base, segments, chart)


def _pending_rebuild(question: str, history: list[dict], anchor,
                     catalog, glossary=None, tenant_id: str = ""):
    """Transform turn after a clarified/failed intended question:
    rebuild THAT intended question with the named slot changed,
    never slot-gate/transform against the stale answered anchor.
    Returns a classify_turn decision dict or None."""
    pending = _pending_turn(history)
    if pending is None:
        return None
    state = pending.get("state") or {}
    intended = str(state.get("intended_question")
                   or pending.get("question") or "").strip()
    if not intended:
        return None
    normalised = normalise_sentence_followup(question)
    kind = followup_kind(normalised, tenant_id)
    bare = re.sub(r"\s+", " ", normalised.lower()).strip(" ?.!,")
    # only short, unambiguous transform shapes rebuild the intent;
    # a complete new question falls through to normal classification
    short_transform = (
        kind == "granularity"
        or kind in ("month_filter", "sort", "aggregate_switch")
        or (kind == "top_n" and len(bare.split()) <= 4)
        or (kind == "chart" and len(bare.split()) <= 6)
        or (kind in ("constraint", "value_only")
            and len(bare.split()) <= 4)
        or (kind in ("dimension", "breakdown")
            and len(bare.split()) <= 4)
        or (kind == "add_measure" and len(bare.split()) <= 5))
    if not short_transform:
        return None
    if kind == "granularity":
        gran_word = next((w for w in _GRANULARITY_WORDS
                          if re.search(rf"\b{w}\b", bare)), "")
        if not gran_word:
            unit = _granularity_of(bare)
            gran_word = next((w for w, g in _GRANULARITY_WORDS.items()
                              if g == unit), "")
        if not gran_word:
            return None
        base_intended = intended
        # intended was itself only a granularity switch: its entity
        # lives in the anchor's canonical question, rebuild from there
        if followup_kind(intended, tenant_id) == "granularity" \
                and anchor and anchor.get("question"):
            base_intended = anchor["question"]
        rebuilt = _replace_granularity(base_intended, gran_word)
        return {"decision": "new", "kind": "granularity_rebuild",
                "reason": "granularity switch rebuilds the intended "
                          "question, not the stale anchor",
                "anchor": anchor, "question": rebuilt}
    # other transforms: only rebuild a substantive intended question
    if len(intended.split()) < 2 or \
            followup_kind(intended, tenant_id):
        return None
    if kind == "month_filter":
        rebuilt = f"{intended} {bare}"
    elif kind == "top_n":
        m = re.search(r"(top|bottom|first|last|limit)(?:\s+to)?\s+(\d+)",
                      bare)
        if not m:
            return None
        rebuilt = f"{intended} top {m.group(2)}"
    elif kind == "chart":
        chart_type = next((t for t in ("pie", "bar", "line", "donut",
                                       "area", "scatter")
                           if re.search(rf"\b{t}\b", bare)), "")
        rebuilt = intended + (f". give as {chart_type} chart"
                              if chart_type else ". give as chart")
    elif kind in ("dimension", "breakdown"):
        m = re.search(r"\bby\s+(.+)$", bare)
        rebuilt = f"{intended} by {m.group(1)}" if m else intended
    elif kind == "add_measure":
        rebuilt = f"{intended} — follow-up: also show " + re.sub(
            r"^(add|include|also show|show also|also add)\s+", "",
            bare)
    elif kind == "sort":
        rebuilt = f"{intended} — follow-up: {bare}"
    elif kind == "aggregate_switch":
        rebuilt = f"{intended} — follow-up: {bare}"
    else:  # constraint / value_only: append the named filter
        if bare in intended.lower():
            rebuilt = intended
        else:
            rebuilt = f"{intended} {bare}"
    return {"decision": "new", "kind": "pending_rebuild",
            "reason": "transform rebuilds the intended question, "
                      "not the stale anchor",
            "anchor": anchor, "question": rebuilt}


def classify_turn(question: str, history: list[dict], catalog=None,
                  tenant_id: str = "", glossary=None) -> dict:
    """Decide follow-up vs new question vs ambiguous.

    Follow-up: inherit the anchor turn's slots (entity, measure,
    dimension, filters, sort, limit, chart) and change only the
    named slot.  New: reset — no slot inheritance, prompt says so.
    Ambiguous: short ungrounded turn; caller clarifies instead of
    silently inheriting or resetting."""
    anchor = next((h for h in history or [] if h.get("sql")), None)
    q = re.sub(r"\s+", " ", (question or "")).strip()
    _bare = q.lower().strip(" ?.!,")
    if re.fullmatch(r"(show|list|display|give me|what are|what)?\s*"
                    r"(the\s+)?(tables|schema|database schema|"
                    r"table list|list of tables|columns|metadata)", _bare):
        return {"decision": "new", "kind": "metadata",
                "reason": "bare metadata request is always new",
                "anchor": anchor, "question": q}
    if _RESET.search(q):
        return {"decision": "new", "kind": "reset",
                "reason": "explicit reset", "anchor": anchor,
                "question": _RESET.sub("", q).strip()}
    _head_state = (history[0].get("state") or {}) if history else {}
    if isinstance(_head_state, dict) and \
            _head_state.get("context_cleared"):
        return {"decision": "new", "kind": "",
                "reason": "context was reset", "anchor": None,
                "question": q}
    if anchor is None:
        rebuilt = _pending_rebuild(q, history or [], None, catalog,
                                   glossary, tenant_id)
        if rebuilt is not None:
            return rebuilt
        return {"decision": "new", "kind": "", "reason": "no anchor",
                "anchor": None, "question": question}
    offered = []
    state = anchor.get("state") or {}
    if isinstance(state, dict):
        offered = [str(x).lower().strip(" ?.!") for x in
                   state.get("followups") or []]
    if q.lower().strip(" ?.!") in offered:
        return {"decision": "followup", "kind": "suggestion",
                "reason": "selected offered follow-up",
                "anchor": anchor,
                "question": normalise_sentence_followup(q)}
    normalised = normalise_sentence_followup(q)
    _anchor_state = anchor.get("state") or {}
    _anchor_raw = str(_anchor_state.get(
        "raw_question", "")).lower().strip(" ?.!,") \
        if isinstance(_anchor_state, dict) else ""
    _anchor_qs = {(anchor.get("question") or "").lower().strip(" ?.!,"),
                  _anchor_raw}
    if q.lower().strip(" ?.!,") in _anchor_qs:
        _anchor_decision = (_anchor_state.get("decision") or {}) \
            if isinstance(_anchor_state, dict) else {}
        if q.lower().strip(" ?.!,") == _anchor_raw and \
                _anchor_decision.get("decision") == "followup":
            # Repeating the last follow-up/chip exactly is an
            # idempotent follow-up (same result), never a standalone
            # re-ask that loses the anchor slots.
            return {"decision": "followup",
                    "kind": followup_kind(normalised, tenant_id)
                    or _anchor_decision.get("kind", "")
                    or "repeat_followup",
                    "reason": "exact repeat of applied follow-up",
                    "anchor": anchor, "question": normalised}
        return {"decision": "new", "kind": "repeat",
                "reason": "exact re-ask of previous question",
                "anchor": anchor, "question": q}
    _pending = _pending_turn(history or [])
    if _pending is not None:
        _intended = str((_pending.get("state") or {}).get(
            "intended_question") or _pending.get("question")
            or "").strip()
        if _intended and q.lower().strip(" ?.!,") == \
                _intended.lower().strip(" ?.!,"):
            return {"decision": "new", "kind": "pending_repeat",
                    "reason": "re-ask of intended question",
                    "anchor": anchor, "question": q}
        rebuilt = _pending_rebuild(q, history or [], anchor, catalog,
                                   glossary, tenant_id)
        if rebuilt is not None:
            return rebuilt
    # complete standalone question wins over a starter word:
    # "Now show total revenue by channel" / "And how many orders
    # by status?" reset; anaphora keeps it a follow-up.
    _mentions0 = _catalog_mentions(q, catalog, glossary)
    if _mentions0 and not re.search(
            r"\b(it|that|this|those|these|them|same|previous|above|"
            r"earlier|instead)\b", q, re.I) and re.search(
            r"\b(how many|how much|total|average|avg|sum|count|list|"
            r"show|top|bottom|compare)\b", q, re.I) and \
            len(q.split()) >= 4 and re.search(r"\b(by|per)\b", q, re.I):
        return {"decision": "new", "kind": "",
                "reason": "complete standalone question",
                "anchor": anchor, "question": q}
    if catalog is not None and re.fullmatch(
            r"[a-z][a-z0-9_ ]*\??", _bare):
        _tables = {t.name.lower() for t in catalog.tables} | \
            {_singular(t.name.lower()) for t in catalog.tables} | \
            {t.name.lower().replace("_", " ") for t in catalog.tables}
        if _bare in _tables:
            return {"decision": "new", "kind": "bare_table",
                    "reason": "bare table noun is a new question",
                    "anchor": anchor, "question": q}
    if _granularity_entity_question(q, catalog, glossary):
        return {"decision": "new", "kind": "granularity_entity",
                "reason": "complete granularity + entity question",
                "anchor": anchor, "question": q}
    kind = followup_kind(normalised, tenant_id)
    if kind:
        return {"decision": "followup", "kind": kind,
                "reason": f"transform cue ({kind})", "anchor": anchor,
                "question": normalised}
    words = normalised.lower().strip(" ?.!").split()
    if len(words) <= 3 and catalog is not None:
        cfg = _followup_cfg(tenant_id)
        if _resolve_value_only(normalised, anchor,
                               anchor.get("question", ""), catalog,
                               cfg, tenant_id):
            return {"decision": "followup", "kind": "value_only",
                    "reason": "bare grounded value", "anchor": anchor,
                    "question": normalised}
        if _applied_constraint(normalised, anchor, catalog):
            return {"decision": "followup", "kind": "value_only",
                    "reason": "already-applied constraint repeat",
                    "anchor": anchor, "question": normalised}
        hit = _match_column(normalised, _prev_tables(anchor, catalog)
                            or list(catalog.tables))
        if hit:
            return {"decision": "followup", "kind": "bare_column",
                    "reason": "bare dimension/measure column",
                    "anchor": anchor, "question": normalised}
        return {"decision": "ambiguous", "kind": "bare_unknown",
                "reason": "short turn grounds to nothing",
                "anchor": anchor, "question": normalised}
    mentions = _catalog_mentions(q, catalog, glossary)
    standalone_cue = bool(re.search(
        r"\b(how many|how much|total|average|avg|sum|count|list|show|"
        r"top|bottom|by|per|where|which|what is|give me)\b", q, re.I))
    if mentions and standalone_cue and not _ANAPHORA.search(q):
        return {"decision": "new", "kind": "",
                "reason": "standalone catalog question",
                "anchor": anchor, "question": q}
    if _ANAPHORA.search(q):
        return {"decision": "followup", "kind": "constraint",
                "reason": "anaphoric reference to previous result",
                "anchor": anchor, "question": normalised}
    if mentions and len(words) >= 5:
        return {"decision": "new", "kind": "",
                "reason": "catalog question, no anaphora",
                "anchor": anchor, "question": q}
    return {"decision": "ambiguous", "kind": "",
            "reason": "cannot tell follow-up from new question",
            "anchor": anchor, "question": q}


def conversation_prompt(decision: dict, history: list[dict],
                        slots: dict | None = None) -> str:
    """Prompt section for a real LLM: decision + last turns + slots.

    Mock mode uses the same decision/slots deterministically in
    planner transforms; the LLM gets them as explicit context so it
    inherits or resets exactly the same way."""
    if not history:
        return ""
    lines = ["CONVERSATION CONTEXT (most recent last):"]
    for turn in reversed((history or [])[:10]):
        lines.append(f"Q: {turn.get('question', '')}")
        if turn.get("sql"):
            lines.append(f"SQL: {turn['sql']}")
        if turn.get("answer"):
            lines.append(f"A: {str(turn['answer'])[:200]}")
    if decision.get("decision") == "followup":
        lines.append(
            "DECISION: FOLLOW-UP. Inherit every slot of the last "
            "query (entity, measure, dimension, filters, sort, "
            "limit, chart) and change ONLY the slot this turn "
            f"names (kind={decision.get('kind', '')}).")
    elif decision.get("decision") == "new":
        lines.append(
            "DECISION: NEW QUESTION. Reset all previous slots; do "
            "not inherit filters, grouping, sort, limit or chart "
            "from earlier turns.")
        if decision.get("kind") in ("granularity_rebuild",
                                    "pending_rebuild"):
            lines.append(
                "The current question was rebuilt from the "
                "clarified intended question with only the named "
                "slot changed; answer it as written, never from "
                "the older answered query.")
    else:
        lines.append(
            "DECISION: AMBIGUOUS. Ask a clarifying question "
            "instead of guessing; run no SQL.")
    if slots:
        lines.append(f"INHERITED SLOTS: {slots}")
    return "\n".join(lines)


def explain_answer(prev: dict) -> str:
    """Grounded 'why' explanation from the stored result rows.

    States what drives the number (top contributor, share, spread)
    and that correlation in one result is not proof of cause."""
    state = prev.get("state") or {}
    columns = state.get("columns") or []
    rows = state.get("rows") or []
    lines = [f"That was the answer to: {prev.get('question', '')}",
             str(prev.get("answer", ""))]
    numeric = []
    if columns and rows:
        for idx in range(len(columns)):
            vals = [r[idx] for r in rows
                    if idx < len(r) and isinstance(r[idx], (int, float))]
            if len(vals) == len(rows) and vals:
                numeric.append((idx, vals))
    if numeric and len(rows) >= 2:
        idx, vals = numeric[-1]
        total = sum(vals)
        top_i = max(range(len(vals)), key=lambda i: vals[i])
        label = rows[top_i][0] if rows[top_i] else top_i
        lines.append(
            f"Why it looks high: {label} is the largest "
            f"{columns[idx]} at {vals[top_i]:,.2f}"
            + (f" ({vals[top_i] / total * 100:.1f}% of the total "
               f"{total:,.2f})" if total else "")
            + f"; values range {min(vals):,.2f} to {max(vals):,.2f} "
              f"across {len(rows)} groups, average "
              f"{total / len(vals):,.2f}. The top group(s) pull the "
              f"overall figure up.")
    elif numeric:
        idx, vals = numeric[-1]
        lines.append(
            f"The {columns[idx]} value is {vals[0]:,.2f} for the "
            f"filters/grouping in that query; break it down by a "
            f"dimension to see which group drives it.")
    lines.append(
        "That explains the composition of the result; one query "
        "alone does not prove the underlying cause.")
    if prev.get("sql"):
        lines.append(f"SQL used: {prev['sql']}")
    return "\n".join(lines)
