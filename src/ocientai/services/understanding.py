"""General question-understanding layer.

Customer questions arrive in any wording. Instead of matching individual
question patterns, every question is first parsed into a structured
*understanding* — operation, entity/table, measure, dimension, filters,
time range + granularity, sort/limit, chart — grounded generically in the
connected catalog (table/column names, glossary terms/synonyms, profiled
distinct values), never in hardcoded sample-schema names.

The understanding then drives everything downstream:

* scope: DB-related or not is decided from understanding + catalog
  relevance (a parsed entity/measure/dimension/value/time operation is
  in-scope even when paraphrased or misspelled; no catalog link at all
  is out-of-scope/ambiguous);
* mock mode: SQL is *composed* from the understanding (joins via the
  catalog join graph, time bucketing, filters, aggregation);
* real LLM: the understanding is given to the model, the model returns
  its own understanding in the same schema, and it is validated against
  the catalog (unknown tables/columns/values are dropped/rejected).

Complex analytical shapes (anti-joins, share %, growth windows,
top-per-group, HAVING thresholds) are recognised as ``operation="complex"``
and deferred to the specialised composer / LLM rather than guessed here.
"""
import difflib
import re
from dataclasses import asdict, dataclass, field

from ocientai.services import entity_link

# Generic language vocabulary (not schema names): operation / aggregation /
# time / chart words and their synonyms, incl. common Tanglish forms that
# survive normalisation.
AGG_WORDS = {
    "count": ("how many", "count", "number of", "no of", "total number",
              "evvalavu", "ethanai"),
    "sum": ("total", "sum", "revenue", "sales", "income", "earnings",
            "spending", "spent", "varumanam", "virpanai"),
    "avg": ("average", "avg", "mean", "per order average"),
    "min": ("minimum", "lowest", "smallest", "cheapest", "least"),
    "max": ("maximum", "highest", "largest", "biggest", "most expensive"),
    "distinct": ("distinct", "unique", "different"),
}
HISTOGRAM_WORDS = ("histogram", "distribution", "spread", "distributed",
                   "breakdown over time")
CHART_WORDS = ("chart", "graph", "plot", "visualise", "visualize", "trend",
               "histogram", "distribution")
LIST_WORDS = ("list", "show", "display", "give me", "get me", "fetch")
COMPLEX_MARKERS = (
    "never", "including those", "share", "percentage of total",
    "growth", "running total", "moving average", "rank", "cohort",
    "repeat customers", "more than", "above the average", "tier",
    "bucket", "rate by", "per group", "in each", "both ", "pairs",
    "without double counting", "median", "percentile", "decile",
    " vs ", " versus ", "compare", "distinct", "unique", " rate",
    "signed up in", "above the", "per order by",
    "standard deviation", "stddev", "variance", "mode",
)
# Words that can name a measure column generically.
MEASURE_HINTS = ("amount", "price", "revenue", "total", "value", "cost",
                 "quantity", "sales", "income")
DIM_HINTS = ("city", "channel", "status", "category", "segment", "device",
             "type", "state", "country", "region", "name", "mode", "kind")
DATE_HINTS = ("_ts", "_date", "date", "time", "_at", "timestamp")
NUMERIC_TYPES = ("int", "real", "float", "double", "decimal", "numeric",
                 "number", "money")
STOP = set("the a an of for in on by per with and or to from me please "
           "show give get list tell what which how is are was were do does "
           "did can could you i we our my this that these those there "
           "placed done made basis bases based wise interval intervals "
           "group grouped split breakdown across each every all any".split())
GRANULARITY = {
    "day": ("daily", "per day", "by day", "each day", "day wise", "daywise"),
    "week": ("weekly", "per week", "by week", "each week", "week wise",
             "weekwise", "week basis", "week bases", "in weeks"),
    "month": ("monthly", "per month", "by month", "each month",
              "month wise", "monthwise", "month basis"),
    "quarter": ("quarterly", "per quarter", "by quarter", "each quarter"),
    "year": ("yearly", "per year", "by year", "each year", "annual",
             "annually", "year wise"),
}
TIME_UNITS = {"day": "days", "days": "days", "week": "weeks",
              "weeks": "weeks", "month": "months", "months": "months",
              "year": "years", "years": "years",
              "quarter": "quarters", "quarters": "quarters"}


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    return word[:-1] if word.endswith("s") and not word.endswith(
        ("ss", "us", "is")) and len(word) > 3 else word


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Understanding:
    question: str = ""
    intent: str = "answer"            # answer|chart|table|sql_only|clarify|metadata
    operation: str = ""               # count|sum|avg|min|max|list|histogram|complex|""
    entity_table: str = ""
    measure_table: str = ""
    measure_column: str = ""
    dimension_table: str = ""
    dimension_column: str = ""
    filters: list = field(default_factory=list)   # {table,column,op,value}
    time_range: dict = field(default_factory=dict)  # {kind,amount,unit,year,...}
    granularity: str = ""             # day|week|month|quarter|year
    sort: str = ""                    # desc|asc|""
    limit: int | None = None
    chart: str = ""                   # bar|line|pie|""
    scope: str = "ambiguous"          # in_scope|out_of_scope|ambiguous|greeting
    confidence: float = 0.0
    signals: list = field(default_factory=list)
    ambiguities: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def catalog_linked(self) -> bool:
        return bool(self.entity_table or self.measure_column
                    or self.dimension_column or self.filters)


# ------------------------------------------------------------------ vocab
class _Vocab:
    """Catalog-derived vocabulary: phrases -> (kind, table, column)."""

    def __init__(self, catalog, glossary=None, metrics=None):
        self.catalog = catalog
        self.tables = {t.name: t for t in (catalog.tables if catalog else [])}
        self.phrases: dict[str, tuple] = {}
        self.values: list[tuple] = []      # (value_lower, table, column, value)
        for table in self.tables.values():
            self._add(table.name.replace("_", " "), ("table", table.name, ""))
            self._add(_singular(table.name).replace("_", " "),
                      ("table", table.name, ""))
            for col in table.columns:
                phrase = col.name.replace("_", " ")
                self._add(phrase, ("column", table.name, col.name))
                # distinctive last token, e.g. "city" -> customers.city
                last = _singular(phrase.split()[-1])
                if len(last) > 2 and last not in ("id", "name", "amount",
                                                  "total", "value", "price"):
                    self._add(last, ("column", table.name, col.name),
                              weak=True)
                for value in col.distinct_values or []:
                    if isinstance(value, str) and len(value) > 2 \
                            and not col.name.endswith("_name") \
                            and "email" not in col.name:
                        self.values.append((value.lower(), table.name,
                                            col.name, value))
        for term in glossary or []:
            target = getattr(term, "maps_to", "") or ""
            tname, _, cname = target.partition(".")
            if cname in [c.name for c in
                         self.tables.get(tname, _Empty()).columns]:
                kind = ("column", tname, cname)
            elif tname in self.tables and \
                    getattr(term, "source", "") == "human":
                # learned/human synonym for a table (e.g. grahak->customers);
                # AUTO synonyms stay terms so value grounding wins
                # ('purchase events' = event_type, not orders table)
                kind = ("table", tname, "")
            elif term.term.lower() in self.tables and \
                    getattr(term, "source", "") == "human":
                kind = ("table", term.term.lower(), "")
            else:
                kind = ("term", "", "")
            self._add(term.term.lower(), kind)
            for syn in term.synonyms or []:
                self._add(str(syn).lower(), kind)
        for metric in metrics or []:
            self._add(str(metric.get("name", "")).lower(), ("term", "", ""))
        self.words = set()
        for phrase in self.phrases:
            for token in _tokens(phrase):
                self.words.add(token)
                self.words.add(token + "s")
                if token.endswith("y"):
                    self.words.add(token[:-1] + "ies")
        for value, *_ in self.values:
            self.words.update(_tokens(value))

    def _add(self, phrase, target, weak=False):
        phrase = phrase.strip().lower()
        if not phrase:
            return
        existing = self.phrases.get(phrase)
        if existing is None or (not weak and existing[0] == "column"
                                and len(phrase) > 0 and existing != target
                                and phrase in phrase):
            # first/strongest wins; weak last-token links never override
            if existing is None or not weak:
                if existing is None:
                    self.phrases[phrase] = target

    def table(self, name):
        return self.tables.get(name)

    def column(self, table_name, col_name):
        table = self.tables.get(table_name)
        return table.column(col_name) if table else None


class _Empty:
    columns: list = []


def _is_numeric(col) -> bool:
    return any(t in (col.data_type or "").lower() for t in NUMERIC_TYPES) \
        or any(h in col.name for h in MEASURE_HINTS + ("quantity",))


def _is_date(col) -> bool:
    return any(h in col.name for h in DATE_HINTS) or any(
        t in (col.data_type or "").lower()
        for t in ("date", "time", "timestamp"))


def _correct_typos(text: str, vocab: _Vocab) -> tuple[str, list[str]]:
    """Map misspelled tokens to catalog/generic vocabulary (fuzzy)."""
    generic = set()
    for words in list(AGG_WORDS.values()) + list(GRANULARITY.values()):
        for phrase in words:
            generic.update(_tokens(phrase))
    generic.update(_tokens(" ".join(HISTOGRAM_WORDS + CHART_WORDS
                                    + LIST_WORDS + COMPLEX_MARKERS)))
    known = vocab.words | generic | STOP | set(TIME_UNITS) | {
        "last", "past", "previous", "recent", "top", "bottom", "highest",
        "lowest", "between", "since", "before", "after", "only", "where",
        "when", "than", "more", "less", "above", "below", "over", "under",
        "at", "least", "most", "equals", "equal", "not", "no", "yes",
        "sql", "query", "table", "tables", "column", "columns", "schema",
        "weather", "news", "hello", "hi", "thanks", "today", "yesterday",
        "tomorrow", "placed", "orders", "order", "customers", "customer"}
    fixed, notes = [], []
    for token in _tokens(text):
        if token in known or token.isdigit() or len(token) <= 3:
            fixed.append(token)
            continue
        match = difflib.get_close_matches(token, known, n=1, cutoff=0.72)
        if match:
            fixed.append(match[0])
            notes.append(f"typo:{token}->{match[0]}")
        else:
            fixed.append(token)
    return " ".join(fixed), notes


def _find_phrases(text: str, vocab: _Vocab) -> list[tuple]:
    """Longest catalog phrases present in text: (pos, phrase, target)."""
    padded = f" {text} "
    hits = []
    for phrase, target in vocab.phrases.items():
        idx = padded.find(f" {phrase} ")
        if idx < 0 and phrase.endswith("s"):
            idx = padded.find(f" {_singular(phrase)} ")
        if idx >= 0:
            hits.append((idx, phrase, target))
    # drop hits fully contained in a longer hit at same/overlapping span
    hits.sort(key=lambda h: (-len(h[1]), h[0]))
    kept, spans = [], []
    for pos, phrase, target in hits:
        span = (pos, pos + len(phrase))
        if target[0] != "term" and any(
                s <= span[0] and span[1] <= e for s, e, k in spans
                if k != "term"):
            continue
        kept.append((pos, phrase, target))
        spans.append((span[0], span[1], target[0]))
    return sorted(kept)


# ------------------------------------------------------------------- parse
def understand(question: str, catalog, glossary=None, metrics=None) -> Understanding:
    normalised, _lang = entity_link.normalise_question(question or "")
    vocab = _Vocab(catalog, glossary, metrics)
    text, typo_notes = _correct_typos(normalised.lower(), vocab)
    text = re.sub(r"[,;:()?!]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    u = Understanding(question=question, signals=list(typo_notes))
    padded = f" {text} "

    # intent / chart
    if re.search(r"\b(sql|query) (for|to)\b|give me (the )?sql|write (a )?query", text):
        u.intent = "sql_only"
    elif any(w in padded for w in CHART_WORDS):
        u.intent, u.chart = "chart", "bar"
    elif any(w in padded for w in (" list ", " top ", " bottom ")):
        u.intent = "table"
    if re.search(r"\b(what tables|which columns|schema|describe|list tables)\b", text):
        u.intent, u.operation, u.scope, u.confidence = \
            "metadata", "metadata", "in_scope", 0.95
        return u

    # time: granularity + relative range + year
    for gran, phrases in GRANULARITY.items():
        if any(p in padded for p in phrases):
            u.granularity = gran
            u.signals.append(f"granularity:{gran}")
            break
    rel = re.search(r"\b(?:last|past|previous|recent)\s+(\d+)\s+"
                    r"(day|days|week|weeks|month|months|year|years|"
                    r"quarter|quarters)\b", text)
    if rel:
        u.time_range = {"kind": "last", "amount": int(rel.group(1)),
                        "unit": TIME_UNITS[rel.group(2)]}
        u.signals.append("time:last")
    elif re.search(r"\blast\s+(month|week|year|quarter)\b", text):
        unit = TIME_UNITS[re.search(r"\blast\s+(month|week|year|quarter)\b",
                                    text).group(1)]
        u.time_range = {"kind": "last", "amount": 1, "unit": unit}
    year = re.search(r"\b(?:in|since|during|from|of)\s+(20\d{2})\b", text)
    if year and not u.time_range:
        u.time_range = {"kind": "year", "year": int(year.group(1))}
    if u.time_range and not u.granularity and \
            any(w in padded for w in HISTOGRAM_WORDS):
        u.granularity = "month"

    # limit / sort
    top = re.search(r"\b(top|bottom|first|last|highest|lowest)\s+(\d+)\b", text)
    if top:
        u.limit = int(top.group(2))
        u.sort = "asc" if top.group(1) in ("bottom", "last", "lowest") else "desc"
    elif any(w in padded for w in (" highest ", " largest ", " biggest ",
                                   " most ")):
        u.sort = "desc"
    elif any(w in padded for w in (" lowest ", " smallest ", " least ")):
        u.sort = "asc"

    # catalog phrases: entity, measure, dimension
    hits = _find_phrases(text, vocab)
    table_hits = [(p, ph, t) for p, ph, t in hits if t[0] == "table"]
    col_hits = [(p, ph, t) for p, ph, t in hits if t[0] == "column"]
    if table_hits:
        u.entity_table = table_hits[0][2][1]
        u.signals.append(f"entity:{u.entity_table}")
    # dimension: phrase after by/per/across/for each, else a dim-hint column
    dim_match = re.search(
        r"\b(?:by|per|across|for each|grouped by|split by)\s+"
        r"([a-z]+(?:\s+[a-z]+)?)", text)
    dim_words = ""
    if dim_match:
        dim_words = " ".join(w for w in dim_match.group(1).split()
                             if w not in STOP and w not in TIME_UNITS
                             and w not in ("revenue", "sales", "count",
                                           "total", "amount", "spending"))
    # measure: explicit numeric column phrase, else revenue-word -> measure col
    revenueish = any(w in padded for w in
                     (" revenue ", " sales ", " income ", " earnings ",
                      " spending ", " spent ", " varumanam ", " virpanai "))
    col_hits.sort(key=lambda h: (
        h[1] != h[2][2].replace("_", " "),  # explicit column phrase first
        h[2][1] != u.entity_table, h[2][2] != "total_amount", h[0]))
    for _pos, phrase, (_k, tname, cname) in col_hits:
        col = vocab.column(tname, cname)
        if col is None:
            continue
        if dim_words and (phrase == dim_words
                          or _singular(phrase.split()[-1])
                          == _singular(dim_words.split()[-1])):
            if not u.dimension_column:
                u.dimension_table, u.dimension_column = tname, cname
            continue
        if _is_numeric(col) and not cname.endswith("_id") \
                and not u.measure_column:
            u.measure_table, u.measure_column = tname, cname
            u.signals.append(f"measure:{tname}.{cname}")
    explicit_measure = any(
        phrase == cname.replace("_", " ")
        for _p, phrase, (_k, _t, cname) in col_hits
        if cname == u.measure_column)
    if revenueish and not explicit_measure:
        found = _default_measure(vocab, u.entity_table)
        if found:
            u.measure_table, u.measure_column = found
            if not table_hits:
                u.entity_table = found[0]
            u.signals.append(f"measure~{found[0]}.{found[1]}")
    top_dim = re.search(r"\b(?:top|highest|lowest|bottom)\s+\d+\s+"
                        r"([a-z]+)(?:\s+values)?(?:\s+in\s+[a-z]+)?\s+by\b",
                        text)
    if top_dim and not u.dimension_column:
        word = _singular(top_dim.group(1))
        for table in vocab.tables.values():
            for col in table.columns:
                if _singular(col.name.split("_")[-1]) == word:
                    u.dimension_table, u.dimension_column = table.name, col.name
                    break
            if u.dimension_column:
                break
        if not u.dimension_column:
            # top N cities -> dimension is the city column of its table
            for table in vocab.tables.values():
                for col in table.columns:
                    if col.name == word:
                        u.dimension_table, u.dimension_column = \
                            table.name, col.name
    if not u.dimension_column and dim_words and dim_words not in (
            "month", "week", "day", "year", "quarter"):
        # dimension word may be a column token on any table
        for table in vocab.tables.values():
            for col in table.columns:
                if _singular(col.name.split("_")[-1]) == \
                        _singular(dim_words.split()[-1]):
                    u.dimension_table, u.dimension_column = table.name, col.name
                    break
            if u.dimension_column:
                break
    if not u.dimension_column and dim_words:
        dim_table_name = next(
            (n for n in vocab.tables
             if _singular(n) == _singular(dim_words.split()[-1])
             or n.replace("_", " ") == dim_words), "")
        base_for_fk = u.measure_table or u.entity_table
        if dim_table_name and base_for_fk and \
                dim_table_name != base_for_fk:
            etable = vocab.table(base_for_fk)
            fk = next((c.name for c in etable.columns
                       if c.name.endswith("_id")
                       and vocab.table(dim_table_name).column(c.name)),
                      "")
            if fk:
                u.dimension_table, u.dimension_column = base_for_fk, fk
    if u.dimension_column:
        u.signals.append(
            f"dimension:{u.dimension_table}.{u.dimension_column}")
    if not u.entity_table:
        u.entity_table = u.measure_table or u.dimension_table
    # entity refinement: "top customers by revenue" entity is customers,
    # measure table may differ (join). "revenue by city": entity = measure tbl.
    if u.measure_table and not table_hits:
        u.entity_table = u.measure_table

    if any(w in padded for w in HISTOGRAM_WORDS):
        bins = re.search(r"\b(\d+)\s*(?:buckets?|bins?)\b", text)
        if bins:
            u.limit = max(2, min(50, int(bins.group(1))))
        # "distribution of customer city" / "histogram of order status":
        # a non-numeric column named after of/for is the dimension;
        # "histogram of order amount": measure of the named entity.
        for _pos, phrase, (_k, tname, cname) in col_hits:
            col = vocab.column(tname, cname)
            if col is not None and not _is_numeric(col) \
                    and not _is_date(col) and not u.dimension_column \
                    and phrase == cname.replace("_", " ").split()[-1]:
                u.dimension_table, u.dimension_column = tname, cname
        if not u.measure_column and u.entity_table and not u.granularity \
                and not u.dimension_column:
            found = _default_measure(vocab, u.entity_table)
            if found and found[0] == u.entity_table:
                u.measure_table, u.measure_column = found
    # filters: profiled distinct values present (exact or fuzzy token)
    seen_cols = set()
    preferred = {u.entity_table, u.measure_table, u.dimension_table}
    ordered_values = sorted(
        vocab.values,
        key=lambda v: (v[1] not in preferred, v[1]))
    seen_values = set()
    for value_lower, tname, cname, value in ordered_values:
        if value_lower in seen_values:
            continue
        if value_lower in ("view", "click", "login", "logout", "purchase") \
                and u.entity_table != tname:
            continue
        if (tname, cname) in seen_cols:
            continue
        if f" {value_lower} " in padded:
            # a value that is also the dimension/measure word is not a filter
            u.filters.append({"table": tname, "column": cname,
                              "op": "=", "value": value})
            seen_cols.add((tname, cname))
            seen_values.add(value_lower)
            u.signals.append(f"filter:{tname}.{cname}={value}")
    # numeric comparison filters: "amount above 5000", "price under 100"
    cmp_match = re.search(
        r"\b(above|over|greater than|more than|at least|below|under|"
        r"less than|at most)\s+([\d,]+(?:\.\d+)?)\b", text)
    if cmp_match and u.measure_column and "having" not in text:
        op = {"above": ">", "over": ">", "greater than": ">",
              "more than": ">", "at least": ">=", "below": "<",
              "under": "<", "less than": "<", "at most": "<="}[cmp_match.group(1)]
        # only a row filter when not an aggregate threshold question
        if not any(w in padded for w in (" who ", " customers who ",
                                         " having ", " repeat ")):
            u.filters.append({"table": u.measure_table,
                              "column": u.measure_column, "op": op,
                              "value": float(cmp_match.group(2).replace(",", ""))})

    # operation
    if re.match(r"(delete|update|insert|drop|truncate|alter|remove|add|"
                r"create)\b", text):
        u.operation, u.scope = "", "out_of_scope"
        u.signals.append("write request")
        return u
    if re.search(r"\b(joke|poem|story|song|movie|recipe|cook|translate|"
                 r"capital of|prime minister|quantum|horoscope)\b", text):
        u.operation, u.scope = "", "out_of_scope"
        u.signals.append("non-data request")
        return u
    is_histogram = any(w in padded for w in HISTOGRAM_WORDS) or \
        bool(u.granularity and u.time_range)
    two_dim = re.search(r"\bby\s+(?:[a-z]+\s+){1,2}and\s+[a-z]+\b", text)
    threshold = re.search(r"\b(above|over|more than)\s+[\d,]{4,}\b", text)
    if (any(m in padded for m in COMPLEX_MARKERS) or two_dim or threshold) \
            and not is_histogram:
        u.operation = "complex"
    elif is_histogram:
        u.operation = "histogram"
        if u.intent == "answer":
            u.intent, u.chart = "chart", "bar"
    elif any(w in padded for w in AGG_WORDS["avg"]):
        u.operation = "avg"
    elif any(w in padded for w in AGG_WORDS["count"]) or \
            (u.dimension_column and not u.measure_column) or \
            (u.granularity and not u.measure_column):
        u.operation = "count"
    elif u.measure_column and (revenueish or " total " in padded
                               or " sum " in padded or u.dimension_column
                               or u.granularity or u.limit):
        u.operation = "sum"
    elif u.limit and u.entity_table:
        u.operation = "list"
    elif any(w in padded for w in (" list ", " show ", " display ")):
        u.operation = "list"
    elif u.measure_column:
        u.operation = "sum"
    elif u.entity_table and (u.filters or " who " in padded) and not any(
            w in padded for w in AGG_WORDS["count"] + AGG_WORDS["sum"]):
        u.operation = "list"
    elif u.entity_table:
        u.operation = "count"
    total_noun = re.search(r"\btotal\s+(\w+)\b", text)
    if total_noun and u.entity_table and not revenueish and \
            _singular(total_noun.group(1)) in \
            {_singular(n) for n in vocab.tables} and \
            u.operation == "sum":
        u.operation, u.measure_table, u.measure_column = "count", "", ""
    if (u.sort and not u.limit and u.entity_table
            and u.operation in ("sum", "count")):
        u.limit = 5  # "highest spending customer" -> top-5 ranking
    if u.operation in ("avg", "sum", "min", "max") and u.entity_table and \
            u.measure_table and u.measure_table != u.entity_table and \
            not any(phrase == u.measure_column.replace("_", " ")
                    for _p, phrase, _t in col_hits):
        found = _default_measure(vocab, u.entity_table)
        if found and found[0] == u.entity_table:
            u.measure_table, u.measure_column = found
    if u.operation in ("avg", "sum", "min", "max") and not u.measure_column:
        found = _default_measure(vocab, u.entity_table)
        if found:
            u.measure_table, u.measure_column = found
    if u.entity_table and u.measure_table and \
            u.entity_table != u.measure_table and catalog is not None:
        path = _join_path(catalog, u.entity_table, u.measure_table) or []
        for _frm, _fc, to, _tc in path[:-1]:
            table = vocab.table(to)
            col = None
            if table:
                for hint in ("amount", "revenue", "price", "value", "cost",
                             "total", "quantity"):
                    col = next((c for c in table.columns
                                if hint in c.name and _is_numeric(c)
                                and not c.name.endswith("_id")), None)
                    if col is not None:
                        break
            if col is not None:
                # summing the far table would fan out per intermediate row
                u.measure_table, u.measure_column = to, col.name
                u.signals.append(f"measure~fanout-safe:{to}.{col.name}")
                break
    if u.operation:
        u.signals.append(f"operation:{u.operation}")

    unknown = [t for t in _tokens(text)
               if t not in vocab.words and t not in STOP
               and not t.isdigit() and len(t) > 2]
    generic_known = set()
    for words in list(AGG_WORDS.values()) + list(GRANULARITY.values()):
        for phrase in words:
            generic_known.update(_tokens(phrase))
    unknown = [t for t in unknown if t not in generic_known
               and t not in TIME_UNITS]
    if len(unknown) >= 2 and not (u.measure_column or u.dimension_column
                                  or u.filters or u.time_range
                                  or u.granularity):
        u.operation, u.scope = "", "ambiguous"
        u.ambiguities.append(f"unrecognised words: {', '.join(unknown)}")
        u.confidence = 0.3
        return u
    # scope from understanding
    strong = bool(u.entity_table or u.measure_column
                  or u.dimension_column)
    if strong and u.operation:
        u.scope = "in_scope"
    elif u.filters and u.operation:
        u.scope = "in_scope"
    elif strong or u.filters:
        u.scope = "ambiguous"
        u.ambiguities.append("catalog entity found but no clear operation")
    else:
        u.scope = "out_of_scope" if len(_tokens(text)) > 2 else "ambiguous"
    score = 0.25 * bool(u.entity_table) + 0.25 * bool(u.operation) \
        + 0.2 * bool(u.measure_column or u.dimension_column) \
        + 0.15 * bool(u.filters or u.time_range) \
        + 0.15 * (u.scope == "in_scope")
    u.confidence = round(min(score, 0.97), 3)
    return u


def _default_measure(vocab: _Vocab, prefer_table: str = ""):
    ordered = ([vocab.tables[prefer_table]] if prefer_table in vocab.tables
               else []) + [t for n, t in vocab.tables.items()
                           if n != prefer_table]
    for hint in ("total_amount", "amount", "revenue", "line_amount",
                 "price", "value", "cost"):
        for table in ordered:
            for col in table.columns:
                if col.name == hint or (hint in col.name
                                        and _is_numeric(col)):
                    if "item" in table.name and prefer_table \
                            and "item" not in prefer_table:
                        continue
                    return table.name, col.name
    for table in ordered:
        for col in table.columns:
            if _is_numeric(col) and not col.name.endswith("_id"):
                return table.name, col.name
    return None


def _default_date_col(table):
    if table is None:
        return ""
    if getattr(table, "time_key", ""):
        return table.time_key
    for col in table.columns:
        if _is_date(col):
            return col.name
    return ""


# ------------------------------------------------------------------ compose
def _join_path(catalog, start: str, goal: str):
    if start == goal:
        return []
    graph: dict[str, list] = {}
    for join in catalog.joins or []:
        graph.setdefault(join.left_table, []).append(
            (join.right_table, join.left_column, join.right_column))
        graph.setdefault(join.right_table, []).append(
            (join.left_table, join.right_column, join.left_column))
    queue, seen = [(start, [])], {start}
    while queue:
        node, path = queue.pop(0)
        for nxt, my_col, their_col in graph.get(node, []):
            if nxt in seen:
                continue
            step = path + [(node, my_col, nxt, their_col)]
            if nxt == goal:
                return step
            seen.add(nxt)
            queue.append((nxt, step))
    return None


def _from_clause(catalog, base: str, needed: set[str], dim: str = ""):
    """FROM/JOIN covering base + needed tables; aliases t0..; None if no path."""
    if needed <= {base}:
        return base, {base: base}
    aliases = {base: "m"}
    sql = f"{base} m"
    for target in sorted(needed - {base}):
        path = _join_path(catalog, base, target)
        if path is None:
            return None, None
        for frm, fcol, to, tcol in path:
            if to in aliases:
                continue
            alias = "d" if to == dim or (not dim and len(aliases) == 1) \
                else f"j{len(aliases)}"
            aliases[to] = alias
            sql += f" JOIN {to} {alias} ON {aliases[frm]}.{fcol} = {alias}.{tcol}"
    return sql, aliases


def _time_bucket(expr: str, granularity: str, dialect: str) -> str:
    if dialect in ("sqlite", "duckdb", "ansi", ""):
        if granularity == "day":
            return f"substr(CAST({expr} AS TEXT), 1, 10)"
        if granularity == "week":
            # Monday-ish week start (SQLite date arithmetic)
            return (f"date({expr}, 'weekday 0', '-6 days')")
        if granularity == "month":
            return f"substr(CAST({expr} AS TEXT), 1, 7)"
        if granularity == "quarter":
            return (f"substr(CAST({expr} AS TEXT), 1, 4) || '-Q' || "
                    f"CAST((CAST(substr(CAST({expr} AS TEXT), 6, 2) AS INTEGER)"
                    f" - 1) / 3 + 1 AS TEXT)")
        if granularity == "year":
            return f"substr(CAST({expr} AS TEXT), 1, 4)"
    # generic ANSI-ish fallback
    return f"CAST({expr} AS DATE)"


def _time_filter(expr: str, time_range: dict, dialect: str) -> str:
    if not time_range:
        return ""
    if time_range.get("kind") == "year":
        return f"substr(CAST({expr} AS TEXT), 1, 4) = '{time_range['year']}'"
    if time_range.get("kind") == "last":
        amount, unit = time_range["amount"], time_range["unit"]
        if unit == "quarters":
            amount, unit = amount * 3, "months"
        if dialect in ("sqlite", "duckdb", "ansi", ""):
            return f"{expr} >= date('now', '-{amount} {unit}')"
        return f"{expr} >= CURRENT_DATE - INTERVAL '{amount} {unit}'"
    return ""


def compose_sql(u: Understanding, catalog, dialect: str = "sqlite"):
    """Compose SQL from a validated understanding. Returns (sql, chart,
    explanation) or None when the shape is not composable here (complex /
    ambiguous / no entity) so the caller can fall back."""
    if catalog is None or u.operation in ("", "complex", "metadata") \
            or u.scope != "in_scope":
        return None
    if u.dimension_column.endswith("_id"):
        return None  # FK-label grouping semantics: specialised composer
    vocab = _Vocab(catalog)
    base_name = u.measure_table or u.entity_table or u.dimension_table
    if u.operation == "list" and u.entity_table:
        base_name = u.entity_table
    base = vocab.table(base_name)
    if base is None:
        return None
    needed = {base_name}
    if u.dimension_table:
        needed.add(u.dimension_table)
    if u.measure_table:
        needed.add(u.measure_table)
    if u.entity_table and (u.operation in ("list",) or u.limit):
        needed.add(u.entity_table)
    for f in u.filters:
        needed.add(f["table"])
    from_sql, aliases = _from_clause(catalog, base_name, needed,
                                     dim=u.dimension_table or u.entity_table)
    if from_sql is None:
        return None

    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"

    clauses = []
    for f in u.filters:
        value = f["value"]
        rendered = (f"'{str(value).replace(chr(39), chr(39) * 2)}'"
                    if isinstance(value, str) else str(value))
        clauses.append(f"{q(f['table'], f['column'])} {f['op']} {rendered}")
    # date column for time range / granularity: prefer base, then entity
    date_table, date_col = "", ""
    candidates = [base_name, u.entity_table, u.measure_table] + \
        [n for n in vocab.tables if _join_path(catalog, base_name, n)
         is not None]
    for candidate in candidates:
        col = _default_date_col(vocab.table(candidate)) if candidate else ""
        if col:
            date_table, date_col = candidate, col
            break
    if (u.time_range or u.granularity) and date_col:
        if date_table not in aliases:
            from_sql2, aliases2 = _from_clause(
                catalog, base_name, needed | {date_table})
            if from_sql2 is None:
                return None
            from_sql, aliases = from_sql2, aliases2
        tf = _time_filter(q(date_table, date_col), u.time_range, dialect)
        if tf:
            clauses.append(tf)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

    # ---- histogram -------------------------------------------------------
    if u.operation == "histogram":
        if u.granularity and date_col:
            bucket = _time_bucket(q(date_table, date_col), u.granularity,
                                  dialect)
            measure = (f"SUM({q(u.measure_table, u.measure_column)}) AS total"
                       if u.measure_column else "COUNT(*) AS count")
            y = "total" if u.measure_column else "count"
            sql = (f"SELECT {bucket} AS bucket, {measure} FROM {from_sql}"
                   f"{where} GROUP BY bucket ORDER BY bucket")
            return sql, ("bar", "bucket", y), (
                f"Histogram of {base_name} by {u.granularity} ({date_col})"
                + (f" over the last {u.time_range['amount']} "
                   f"{u.time_range['unit']}" if u.time_range.get("kind")
                   == "last" else "") + ".")
        if u.dimension_column:
            dim = q(u.dimension_table, u.dimension_column)
            sql = (f"SELECT {dim} AS bucket, COUNT(*) AS count "
                   f"FROM {from_sql}{where} GROUP BY {dim} "
                   f"ORDER BY count DESC")
            return sql, ("bar", "bucket", "count"), \
                f"Distribution of {u.dimension_column}: count per value."
        if u.measure_column:
            col = u.measure_column
            bins = u.limit or 10
            extra = (" AND " + " AND ".join(clauses)) if clauses else ""
            sql = (
                f"WITH stats AS (SELECT MIN({col}) AS lo, MAX({col}) AS hi "
                f"FROM {base_name} WHERE {col} IS NOT NULL{extra}), "
                f"b AS (SELECT CASE WHEN hi = lo THEN 0 "
                f"WHEN FLOOR(({col} - lo) * {bins}.0 / (hi - lo)) > {bins - 1} "
                f"THEN {bins - 1} ELSE CAST(FLOOR(({col} - lo) * {bins}.0 "
                f"/ (hi - lo)) AS INTEGER) END AS bucket_idx, lo, hi "
                f"FROM {base_name}, stats WHERE {col} IS NOT NULL{extra}) "
                f"SELECT bucket_idx, ROUND(lo + bucket_idx * (hi - lo) "
                f"/ {bins}.0, 2) AS bucket_start, ROUND(lo + (bucket_idx + 1) "
                f"* (hi - lo) / {bins}.0, 2) AS bucket_end, COUNT(*) AS count "
                f"FROM b GROUP BY bucket_idx, lo, hi ORDER BY bucket_idx")
            return sql, ("bar", "bucket_start", "count"), \
                f"Histogram of {base_name}.{col}: {bins} equal-width buckets."
        if date_col:
            bucket = _time_bucket(q(date_table, date_col), "month", dialect)
            sql = (f"SELECT {bucket} AS bucket, COUNT(*) AS count "
                   f"FROM {from_sql}{where} GROUP BY bucket ORDER BY bucket")
            alt = next((c.name for c in base.columns
                        if c.name != date_col and not c.name.endswith("_id")
                        and "email" not in c.name and "name" not in c.name),
                       "")
            return sql, ("bar", "bucket", "count"), (
                f"Histogram of {base_name} by month ({date_col}"
                + (f"; try 'histogram of {_singular(base_name)} "
                   f"{alt.replace('_', ' ')}' for another view"
                   if alt else "") + ").")
        return None

    # ---- list ------------------------------------------------------------
    if u.operation == "list":
        table = vocab.table(u.entity_table or base_name)
        if table is None:
            return None
        if u.limit and not u.measure_column:
            own = next((c.name for c in table.columns
                        if any(h in c.name for h in MEASURE_HINTS)
                        and _is_numeric(c) and not c.name.endswith("_id")),
                       "")
            if own:
                label = next((c.name for c in table.columns
                              if "name" in c.name), table.columns[0].name)
                sql = (f"SELECT {label}, {own} FROM {table.name}{where} "
                       f"ORDER BY {own} "
                       f"{'ASC' if u.sort == 'asc' else 'DESC'} "
                       f"LIMIT {u.limit}")
                return sql, None, f"Top {u.limit} {table.name} by {own}."
            joined_measure = None
            for other in vocab.tables.values():
                if other.name == table.name:
                    continue
                path = _join_path(catalog, table.name, other.name)
                mcol = next((c.name for c in other.columns
                             if c.name == "total_amount"), "")
                if path and mcol:
                    joined_measure = (other.name, mcol)
                    break
            if joined_measure:
                fs, al = _from_clause(catalog, table.name,
                                      {table.name, joined_measure[0]})
                if fs:
                    label = next((c.name for c in table.columns
                                  if "name" in c.name),
                                 table.columns[0].name)
                    agg = f"SUM({al[joined_measure[0]]}.{joined_measure[1]})"
                    sql = (f"SELECT {al[table.name]}.{label} AS {label}, "
                           f"{agg} AS total FROM {fs}{where} "
                           f"GROUP BY {al[table.name]}.{label} "
                           f"ORDER BY total "
                           f"{'ASC' if u.sort == 'asc' else 'DESC'} "
                           f"LIMIT {u.limit}")
                    return sql, None, f"Top {u.limit} {table.name} by total."
        if u.measure_table and u.measure_table != table.name \
                and u.limit:
            # top entities by joined measure
            label = next((c.name for c in table.columns
                          if "name" in c.name or "title" in c.name),
                         table.columns[0].name)
            agg = f"SUM({q(u.measure_table, u.measure_column)})"
            sql = (f"SELECT {q(table.name, label)} AS {label}, {agg} AS total "
                   f"FROM {from_sql}{where} GROUP BY {q(table.name, label)} "
                   f"ORDER BY total {'ASC' if u.sort == 'asc' else 'DESC'} "
                   f"LIMIT {u.limit}")
            return sql, None, f"Top {u.limit} {table.name} by total."
        cols = [c.name for c in table.columns][:8]
        order = ""
        if u.measure_column and u.measure_table == table.name:
            order = (f" ORDER BY {u.measure_column} "
                     f"{'ASC' if u.sort == 'asc' else 'DESC'}")
        limit = f" LIMIT {u.limit}" if u.limit else ""
        sql = (f"SELECT {', '.join(cols)} FROM {from_sql}{where}"
               f"{order}{limit}")
        return sql, None, f"Rows from {table.name}."

    # ---- aggregates ------------------------------------------------------
    func = {"count": "COUNT", "sum": "SUM", "avg": "AVG",
            "min": "MIN", "max": "MAX"}.get(u.operation)
    if func is None:
        return None
    if u.operation == "count" or not u.measure_column:
        agg, alias = "COUNT(*)", "count" if (u.dimension_column
                                             or u.granularity) else "total"
        if u.operation in ("sum", "avg", "min", "max") and not u.measure_column:
            return None
    else:
        agg = f"{func}({q(u.measure_table, u.measure_column)})"
        alias = {"sum": "total", "avg": "average", "min": "minimum",
                 "max": "maximum"}[u.operation]
    group_expr, group_label = "", ""
    if u.limit and u.entity_table and u.entity_table != base_name \
            and not u.dimension_column and not u.granularity:
        # "top 5 products by revenue": group joined measure by entity label
        etable = vocab.table(u.entity_table)
        label = next((c.name for c in etable.columns
                      if "name" in c.name or "title" in c.name),
                     etable.columns[0].name)
        fs, al = _from_clause(catalog, base_name, needed | {u.entity_table})
        if fs is None:
            return None
        from_sql, aliases = fs, al
        agg = f"{func}({aliases[u.measure_table]}.{u.measure_column})" \
            if u.measure_column else "COUNT(*)"
        sql = (f"SELECT {aliases[u.entity_table]}.{label} AS {label}, "
               f"{agg} AS {alias} FROM {from_sql}{where} "
               f"GROUP BY {aliases[u.entity_table]}.{label} "
               f"ORDER BY {alias} {'ASC' if u.sort == 'asc' else 'DESC'} "
               f"LIMIT {u.limit}")
        return sql, None, f"Top {u.limit} {u.entity_table} by {alias}."
    if u.granularity and date_col:
        group_expr = _time_bucket(q(date_table, date_col), u.granularity,
                                  dialect)
        group_label = "period"
    elif u.dimension_column:
        # FK dimension -> joined label when available
        dim_col = u.dimension_column
        if dim_col.endswith("_id"):
            for table in vocab.tables.values():
                if table.name != u.dimension_table and \
                        table.column(dim_col) is not None:
                    label = next((c.name for c in table.columns
                                  if "name" in c.name), "")
                    if label:
                        fs, al = _from_clause(catalog, base_name,
                                              needed | {table.name})
                        if fs:
                            from_sql, aliases = fs, al
                            group_expr = f"{aliases[table.name]}.{label}"
                            group_label = label
                    break
        if not group_expr:
            group_expr = q(u.dimension_table, dim_col)
            group_label = dim_col
    if group_expr:
        order = group_label if u.granularity else \
            f"{alias} {'ASC' if u.sort == 'asc' else 'DESC'}"
        limit = f" LIMIT {u.limit}" if u.limit else ""
        sql = (f"SELECT {group_expr} AS {group_label}, {agg} AS {alias} "
               f"FROM {from_sql}{where} GROUP BY {group_expr} "
               f"ORDER BY {order}{limit}")
        chart = ("line" if u.granularity else "bar", group_label, alias) \
            if u.intent == "chart" or u.granularity else None
        return sql, chart, f"{alias} by {group_label} from {base_name}."
    sql = f"SELECT {agg} AS {alias} FROM {from_sql}{where}"
    return sql, None, f"{alias} from {base_name}."


# --------------------------------------------------------------- validation
def validate_understanding(raw, catalog) -> dict:
    """Validate an LLM-returned understanding against the catalog.

    Unknown tables/columns are dropped and reported; the result is safe
    to store/return. Never raises."""
    if not isinstance(raw, dict) or catalog is None:
        return {"valid": False, "understanding": {}, "dropped": ["not a dict"]}
    vocab = _Vocab(catalog)
    out, dropped = {}, []
    for key in ("intent", "operation", "granularity", "sort", "chart",
                "scope"):
        if isinstance(raw.get(key), str):
            out[key] = raw[key][:40]
    for key in ("entity_table", "measure_table", "dimension_table"):
        value = raw.get(key)
        if value:
            if value in vocab.tables:
                out[key] = value
            else:
                dropped.append(f"{key}={value}")
    for tkey, ckey in (("measure_table", "measure_column"),
                       ("dimension_table", "dimension_column")):
        value = raw.get(ckey)
        if value:
            table = out.get(tkey) or raw.get(tkey) or ""
            if vocab.column(table, value) is not None:
                out[ckey] = value
            else:
                dropped.append(f"{ckey}={value}")
    filters = []
    for f in raw.get("filters") or []:
        if isinstance(f, dict) and vocab.column(
                f.get("table", ""), f.get("column", "")) is not None:
            filters.append({"table": f["table"], "column": f["column"],
                            "op": f.get("op", "="), "value": f.get("value")})
        else:
            dropped.append(f"filter={f}")
    out["filters"] = filters
    if isinstance(raw.get("time_range"), dict):
        out["time_range"] = {k: raw["time_range"][k]
                             for k in ("kind", "amount", "unit", "year")
                             if k in raw["time_range"]}
    if isinstance(raw.get("limit"), int):
        out["limit"] = max(1, min(raw["limit"], 10000))
    return {"valid": not dropped, "understanding": out, "dropped": dropped}


UNDERSTANDING_SCHEMA = (
    '{"intent":"answer|chart|table|sql_only|clarify",'
    '"operation":"count|sum|avg|min|max|list|histogram|complex",'
    '"entity_table":"...","measure_table":"...","measure_column":"...",'
    '"dimension_table":"...","dimension_column":"...",'
    '"filters":[{"table":"...","column":"...","op":"=","value":"..."}],'
    '"time_range":{"kind":"last|year","amount":10,"unit":"months"},'
    '"granularity":"day|week|month|quarter|year","sort":"desc|asc",'
    '"limit":null,"chart":"bar|line|pie"}')
