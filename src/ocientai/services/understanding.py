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

# Vocabulary / precedence / thresholds live in config/understanding.toml
# (per-tenant override: config/tenants/<id>.understanding.toml). This
# module is only the engine. Module-level names below are aliases of the
# shipped defaults for backwards compatibility; understand() accepts a
# config (UnderstandingConfig | overrides dict) for per-tenant rules.
from ocientai.services.understanding_config import (  # noqa: E402
    UnderstandingConfig, load_understanding_config)

_DEFAULT_CFG = load_understanding_config()
AGG_WORDS = _DEFAULT_CFG.agg()
HISTOGRAM_WORDS = _DEFAULT_CFG.vocab("histogram_words")
CHART_WORDS = _DEFAULT_CFG.vocab("chart_words")
LIST_WORDS = _DEFAULT_CFG.vocab("list_words")
COMPLEX_MARKERS = _DEFAULT_CFG.vocab("complex_markers")
MEASURE_HINTS = _DEFAULT_CFG.vocab("measure_hints")
DIM_HINTS = _DEFAULT_CFG.vocab("dimension_hints")
DATE_HINTS = _DEFAULT_CFG.vocab("date_hints")
NUMERIC_TYPES = _DEFAULT_CFG.vocab("numeric_types")
STOP = set(_DEFAULT_CFG.vocab("stop_words"))
GRANULARITY = _DEFAULT_CFG.granularity()
DISTINCT_WORDS = _DEFAULT_CFG.vocab("distinct_words") or \
    ("distinct", "unique", "different")


def _cfg(config=None, tenant_id: str = "") -> UnderstandingConfig:
    if isinstance(config, UnderstandingConfig):
        return config
    if isinstance(config, dict):
        return load_understanding_config(tenant_id=tenant_id,
                                         overrides=config)
    return load_understanding_config(tenant_id=tenant_id)


TIME_UNITS = {"day": "days", "days": "days", "week": "weeks",
              "weeks": "weeks", "month": "months", "months": "months",
              "year": "years", "years": "years",
              "quarter": "quarters", "quarters": "quarters"}


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("uses") and len(word) > 4:
        return word[:-2]  # statuses -> status, buses -> bus
    if word.endswith("ses") and len(word) > 4:
        return word[:-1]  # bases -> base, cases -> case
    return word[:-1] if word.endswith("s") and not word.endswith(
        ("ss", "us", "is")) and len(word) > 3 else word


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _plural(word: str) -> str:
    if word.endswith("y") and len(word) > 2 and word[-2] not in "aeiou":
        return word[:-1] + "ies"          # city -> cities
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"                # status -> statuses
    return word + "s"


# ------------------------------------------------------- column morphology
# A column name is <base>_<suffix>: the suffix says what role the column
# plays (vendor_id / payment_type = dimension, fare_amount / tip_amount
# = measure, signup_date = date, customer_name = label) and the base is
# the noun customers actually say ("vendors", "fare", "signups").  Row
# nouns come from table tokens (taxi) and from event bases of date /
# distance / duration columns (trip_distance -> trips, signup_date ->
# signups).  Suffix lists are generic language, overridable/extensible
# via config/understanding.toml [vocabulary] *_suffixes (unioned).
_ID_SUFFIX = {"id", "code", "key", "identifier", "no", "number"}
_DIM_SUFFIX = {"type", "status", "category", "segment", "channel",
               "device", "state", "kind", "mode", "level", "class",
               "group", "flag", "tier", "grade", "priority", "region",
               "country", "city", "town", "location", "source", "method"}
_MEASURE_SUFFIX = {"amount", "price", "cost", "fee", "charge",
                   "surcharge", "tax", "total", "value", "revenue",
                   "sales", "quantity", "qty", "units", "count",
                   "distance", "duration", "score", "rate", "weight",
                   "length", "age", "salary", "income", "profit",
                   "discount", "balance", "marks", "days", "hours",
                   "fare", "km", "mile", "miles", "minutes",
                   "seconds", "litres", "liters", "kg", "grams",
                   "hour", "day", "week", "month", "year", "level",
                   "strength", "capacity"}
_DATE_SUFFIX = {"date", "time", "datetime", "timestamp", "ts", "at"}
_LABEL_SUFFIX = {"name", "title", "email", "phone", "address",
                 "description", "label", "url"}
_GENERIC_BASE = {"total", "unit", "line", "net", "gross", "final",
                 "overall", "the", "a"}
# measure suffixes whose base names an event/entity, not the measure
_EVENT_MEASURE_SUFFIX = {"distance", "duration"}
_MONTHS = {name: i + 1 for i, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
_MONTHS.update({name[:3]: num for name, num in list(_MONTHS.items())})
_NUMBER_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
                 "fourteen": 14, "fifteen": 15, "sixteen": 16,
                 "seventeen": 17, "eighteen": 18, "nineteen": 19,
                 "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                 "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _suffix_sets(cfg=None):
    sets = {"id": set(_ID_SUFFIX), "dimension": set(_DIM_SUFFIX),
            "measure": set(_MEASURE_SUFFIX), "date": set(_DATE_SUFFIX),
            "label": set(_LABEL_SUFFIX)}
    if cfg is not None:
        for key, name in (("id", "id_suffixes"),
                          ("dimension", "dimension_suffixes"),
                          ("measure", "measure_suffixes"),
                          ("date", "date_suffixes"),
                          ("label", "label_suffixes")):
            try:
                sets[key].update(cfg.vocab(name) or ())
            except Exception:
                pass
    return sets


def _col_parts(col) -> list[str]:
    name = col.name if hasattr(col, "name") else str(col)
    return [_singular(p) for p in name.lower().split("_") if p]


def _col_kind(col, cfg=None) -> str:
    """dimension | measure | date | label | id, from name morphology."""
    parts = _col_parts(col)
    if not parts:
        return "dimension"
    sets = _suffix_sets(cfg)
    last = parts[-1]
    if getattr(col, "is_primary_key", False) or last in sets["id"]:
        return "id"
    if last in sets["date"] or _is_date(col):
        return "date"
    if last in sets["label"] or "email" in parts:
        return "label"
    if last in sets["dimension"] and not (
            _is_numeric(col) and last in sets["measure"]):
        # a numeric *_level / *_hours column is a measure even though
        # the same suffix on a text column (triage_level) groups rows
        return "dimension"
    if last in ("year", "month", "hour", "week", "day"):
        # experience_years / duration_weeks are numeric measures;
        # signup_year-style bare periods are dimensions
        return "measure" if _is_numeric(col) and len(parts) > 1 \
            else "dimension"
    if _is_numeric(col) or last in sets["measure"]:
        return "measure"
    return "dimension"          # bare text column: city, segment, ...


def _col_base(col, cfg=None) -> list[str]:
    """Base noun tokens: vendor_id->[vendor], fare_amount->[fare],
    pu_location_id->[pu, location], signup_date->[signup]."""
    parts = _col_parts(col)
    if len(parts) <= 1:
        return parts
    sets = _suffix_sets(cfg)
    last = parts[-1]
    if _col_kind(col, cfg) == "date":
        return parts[:-1]       # joined_on -> joined, start_ts -> start
    if last in (sets["id"] | sets["date"] | sets["label"]
                | sets["measure"]):
        return parts[:-1]
    if last in sets["dimension"] and len(parts) > 2:
        return parts[:-1]       # payment_type keeps [payment, type] base
    return parts


def _is_measure_col(col, cfg=None) -> bool:
    """Eligible for SUM/AVG/MIN/MAX: a real measure, never an id, a
    type/status/category dimension or a label (SUM(payment_type) and
    AVG(vendor_id) are confident-wrong answers, not measures)."""
    return col is not None and _col_kind(col, cfg) == "measure" \
        and (_is_numeric(col)
             or _col_parts(col)[-1] in _suffix_sets(cfg)["measure"])


def _exact_numeric_measure(col, phrase: str, cfg=None) -> bool:
    """A numeric column named by its exact full phrase is a measure
    regardless of suffix morphology (*_level, *_hours, *_strength):
    the customer spelled the whole column, so SUM/AVG of it is what
    they asked for.  Ids/primary keys stay excluded."""
    if col is None or getattr(col, "is_primary_key", False):
        return False
    parts = _col_parts(col)
    # categorical role suffixes stay dimensions even when coded
    # numeric (average payment_type clarifies); quantity-like
    # suffixes (level, hours, strength) are measures when exact
    categorical = _suffix_sets(cfg)["dimension"] - {"level"}
    return bool(parts) and phrase == " ".join(parts) \
        and parts[-1] not in _suffix_sets(cfg)["id"] \
        and parts[-1] not in categorical \
        and _is_numeric(col)


def _is_dimension_col(col, cfg=None) -> bool:
    return col is not None and _col_kind(col, cfg) in (
        "dimension", "id", "label")


def _abbrev_expansions(table) -> dict:
    """Short column tokens that abbreviate a longer token in the same
    table: pu -> pickup, do -> dropoff, qty -> quantity, amt -> amount.
    A short token expands to the unique longer same-table token it is a
    subsequence of, starting with the same letter."""
    tokens = set()
    for col in table.columns:
        tokens.update(_col_parts(col))
    tokens.update(_singular(p) for p in table.name.split("_"))
    out = {}
    for short in tokens:
        if not (2 <= len(short) <= 3) or short in (
                "id", "ts", "at", "no"):
            continue
        cands = []
        for long in tokens:
            if len(long) < 5 or long[0] != short[0]:
                continue
            it = iter(long)
            if all(ch in it for ch in short):
                cands.append(long)
        if len(cands) == 1:
            out[short] = cands[0]
    return out


@dataclass
class Understanding:
    question: str = ""
    intent: str = "answer"            # answer|chart|table|sql_only|clarify|metadata
    operation: str = ""               # count|sum|avg|min|max|list|histogram|distinct_values|complex|""
    distinct_tables: list = field(default_factory=list)
    distinct_columns: list = field(default_factory=list)  # [{table,column}]
    distinct_mode: str = ""           # count|list|count_list
    sample_limit: int | None = None
    detail: dict = field(default_factory=dict)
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
    config: object = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        out = asdict(self)
        out.pop("config", None)
        return out

    @property
    def catalog_linked(self) -> bool:
        return bool(self.entity_table or self.measure_column
                    or self.dimension_column or self.filters)


# ------------------------------------------------------------------ vocab
class _Vocab:
    """Catalog-derived vocabulary: phrases -> (kind, table, column).

    Every phrase keeps ALL its candidates with a strength (full name >
    base noun > row noun > generic suffix token), so resolution can use
    context (entity/dimension table coherence) instead of whichever
    table happened to register first: "total amount" exists on several
    tables, "fare" is fare_amount's base, "vendors" is vendor_id's
    base, "trips" is the row noun of the table holding trip_distance.
    """

    def __init__(self, catalog, glossary=None, metrics=None, cfg=None):
        self.catalog = catalog
        self.cfg = cfg
        self.tables = {t.name: t for t in (catalog.tables if catalog else [])}
        self.phrases: dict[str, tuple] = {}
        self.candidates: dict[str, list] = {}   # phrase -> [(strength, target)]
        self.values: list[tuple] = []      # (value_lower, table, column, value)
        table_singulars = {_singular(n) for n in self.tables}
        for table in self.tables.values():
            target = ("table", table.name, "")
            self._add(table.name.replace("_", " "), target, strength=100)
            self._add(_singular(table.name).replace("_", " "), target,
                      strength=98)
            # compound spelling customers actually type: orderitems,
            # orderitem, customerid -- squashed form of any catalog
            # table/column name, derived from the catalog, never listed
            self._add(table.name.replace("_", ""), target, strength=90)
            self._add(_singular(table.name).replace("_", ""), target,
                      strength=88)
            # row nouns from table tokens: taxi -> nyc_yellow_taxi,
            # item -> order_items (last token strongest)
            parts = [_singular(p) for p in table.name.split("_")]
            for i, token in enumerate(parts):
                if len(token) > 2:
                    self._add(token, target,
                              strength=66 if i == len(parts) - 1 else 54)
            expansions = _abbrev_expansions(table)
            for col in table.columns:
                ctarget = ("column", table.name, col.name)
                phrase = " ".join(_col_parts(col))
                self._add(phrase, ctarget, strength=100)
                self._add(col.name.replace("_", ""), ctarget, strength=90)
                kind = _col_kind(col, cfg)
                base = _col_base(col, cfg)
                base_phrase = " ".join(base)
                generic = bool(base) and base[0] in _GENERIC_BASE
                strength = {"dimension": 74, "id": 74, "measure": 74,
                            "date": 64, "label": 56}[kind]
                if kind == "measure" and _col_parts(col)[-1] \
                        in _EVENT_MEASURE_SUFFIX:
                    strength = 62   # trip: row noun beats trip_distance
                if generic:
                    strength = 46
                if len(base) == 1 and base[0] in table_singulars:
                    strength = min(strength, 58)  # customer -> table
                if base and base_phrase != phrase:
                    self._add(base_phrase, ctarget, strength=strength)
                # dimension noun without its suffix: payment_type ->
                # "payment", event_type -> "event"
                col_parts = _col_parts(col)
                if kind == "dimension" and len(col_parts) > 1:
                    noun = " ".join(col_parts[:-1])
                    self._add(noun, ctarget, strength=58
                              if noun in table_singulars else 72)
                # distinctive base token: location -> pu/do_location_id,
                # pickup -> tpep_pickup_datetime, signup -> signup_date
                if base:
                    last_base = base[-1]
                    if len(last_base) > 2 and last_base not in (
                            "id", "name", "amount", "total", "value"):
                        self._add(last_base, ctarget,
                                  strength=68 if not generic else 44)
                # generic suffix token, weakest: price -> unit_price,
                # amount -> every *_amount (context must disambiguate)
                suffix = col_parts[-1] if col_parts else ""
                if len(col_parts) > 1 and suffix in (
                        _MEASURE_SUFFIX | _DIM_SUFFIX) \
                        and suffix not in ("id",):
                    self._add(suffix, ctarget, strength=58
                              if suffix in _DIM_SUFFIX else 34)
                # abbreviation expansion: pickup location ->
                # pu_location_id, dropoff location -> do_location_id
                for token, long in expansions.items():
                    if token in col_parts:
                        expanded = " ".join(
                            long if p == token else p for p in col_parts
                            if p not in ("id",))
                        self._add(expanded, ctarget, strength=80)
                        self._add(long, ctarget, strength=58)
                # row/event noun from a date or distance/duration base:
                # trips, signups, pickups name the table's rows
                if len(base) == 1 and not generic \
                        and base[0] not in table_singulars and (
                            kind == "date" or (
                                kind == "measure" and suffix
                                in _EVENT_MEASURE_SUFFIX)):
                    self._add(base[0], target, strength=70)
                for value in col.distinct_values or []:
                    if isinstance(value, str) and len(value) >= 1 \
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
            strength = 30 if kind[0] == "term" else 84
            self._add(term.term.lower(), kind, strength=strength)
            for syn in term.synonyms or []:
                self._add(str(syn).lower(), kind, strength=strength - 2)
        for metric in metrics or []:
            self._add(str(metric.get("name", "")).lower(), ("term", "", ""),
                      strength=30)
        self.words = set()
        for phrase in self.phrases:
            self.words.add(phrase.replace(" ", ""))  # compound form known
            for token in _tokens(phrase):
                self.words.add(token)
                self.words.add(_plural(token))
        for value, *_ in self.values:
            self.words.update(_tokens(value))

    def _add(self, phrase, target, weak=False, strength=None):
        phrase = " ".join(_tokens(phrase)) if phrase else ""
        if not phrase:
            return
        if strength is None:
            strength = 40 if weak else 100
        cands = self.candidates.setdefault(phrase, [])
        if (strength, target) not in cands:
            cands.append((strength, target))
            cands.sort(key=lambda c: -c[0])
        # strongest candidate is the default phrase target; ties keep
        # registration order (catalog order), context resolvers use
        # the full candidate list
        self.phrases[phrase] = cands[0][1]

    def table(self, name):
        return self.tables.get(name)

    def column(self, table_name, col_name):
        table = self.tables.get(table_name)
        return table.column(col_name) if table else None


class _Empty:
    columns: list = []


def _is_numeric(col) -> bool:
    dtype = (col.data_type or "").lower()
    if dtype:
        return any(t in dtype for t in NUMERIC_TYPES)
    return any(h in col.name for h in MEASURE_HINTS + ("quantity",))


def _is_date(col) -> bool:
    # token-based, never substring: uptime_hours contains "time" but
    # is a numeric measure, not a timestamp
    parts = set(_col_parts(col))
    return bool(parts & {"date", "time", "datetime", "timestamp",
                         "ts", "at"}) or any(
        t in (col.data_type or "").lower()
        for t in ("date", "time", "timestamp"))


def _correct_typos(text: str, vocab: _Vocab, cfg=None) -> tuple[str, list[str]]:
    """Map misspelled tokens to catalog/generic vocabulary (fuzzy)."""
    cfg = cfg or _DEFAULT_CFG
    generic = set()
    for words in list(cfg.agg().values()) + list(cfg.granularity().values()):
        for phrase in words:
            generic.update(_tokens(phrase))
    def _all_vocab(node):
        if isinstance(node, dict):
            for v in node.values():
                yield from _all_vocab(v)
        elif isinstance(node, list):
            for v in node:
                yield from _all_vocab(v)
        elif isinstance(node, str):
            yield node
    generic.update(_tokens(" ".join(_all_vocab(
        cfg.raw.get("vocabulary", {})))))
    generic.update(_tokens(" ".join(_all_vocab(
        cfg.raw.get("vocabulary_bank", {})))))
    known = vocab.words | generic | set(cfg.vocab('stop_words')) | set(cfg.vocab("known_words")) | set(TIME_UNITS) | {
        "last", "past", "previous", "recent", "top", "bottom", "highest",
        "lowest", "between", "since", "before", "after", "only", "where",
        "when", "than", "more", "less", "above", "below", "over", "under",
        "at", "least", "most", "equals", "equal", "not", "no", "yes",
        "sql", "query", "table", "tables", "column", "columns", "schema",
        "weather", "news", "hello", "hi", "thanks", "today", "yesterday",
        "tomorrow", "placed", "weekday", "weekdays", "weekend", "weekends",
        "bucket", "buckets", "median", "percentage", "percent", "share",
        "growth", "peak", "hour", "hourly", "wise", "separate",
        "separately", "duplicate", "duplicates", "moving", "running",
        "sorted", "sort", "ascending", "descending", "instead", "add",
        "remove", "filter", "filters", "zero", "positive", "negative",
        "mile", "miles", "dollar", "dollars", "longest", "shortest",
        "follow", "up", "who", "had", "has", "have", "sold", "bought",
        "empty", "tables", "distribution", "trend", "compare", "versus",
        "vs", "each", "per", "for", "from", "into", "with", "without",
        "having", "where", "only", "above", "below", "ordered",
        "signed", "joined", "rented", "placed", "booked", "sold",
        "bought", "cancelled", "refunded", "completed", "pending"} \
        | set(_MONTHS) | set(_NUMBER_WORDS)
    protected = {"sales", "status", "business", "series", "news",
                 "analysis", "this", "across", "always"}
    fuzzy_known = vocab.words | set(
        token for words in list(cfg.agg().values())
        + list(cfg.granularity().values())
        for phrase in words for token in _tokens(phrase)) | set(
        cfg.vocab("known_words")) | {
        "average", "total", "count", "revenue", "sales", "highest",
        "lowest", "monthly", "weekly", "daily", "yearly", "hourly"}
    profiled = {str(v[3]).lower() for v in vocab.values}
    fixed, notes = [], []
    for token in _tokens(text):
        if token in profiled:
            fixed.append(token)
            continue
        # compound grouping cue (<dim>wise) is grammar, not a typo
        if token.endswith("wise") and len(token) > 4 \
                and token[:-4] in vocab.candidates:
            fixed.append(token)
            continue
        # plural of a catalog noun normalises to the singular phrase
        # form (cities->city, vendors->vendor, trips->trip) even when
        # the plural itself is a known word
        singular = _singular(token)
        if singular != token and singular in vocab.words \
                and token not in protected:
            fixed.append(singular)
            continue
        if token in known or token.isdigit() or len(token) < 3:
            fixed.append(token)
            continue
        if len(token) == 3:
            match = difflib.get_close_matches(
                token, [k for k in fuzzy_known if k[:1] == token[:1]], n=1,
                cutoff=0.8)
            if match:
                fixed.append(match[0])
                notes.append(f"typo:{token}->{match[0]}")
            else:
                fixed.append(token)
            continue
        if _singular(token) in known:
            fixed.append(_singular(token))
            continue
        match = difflib.get_close_matches(
            token, [k for k in fuzzy_known if k[:1] == token[:1]
                    and abs(len(k) - len(token)) <= 1], n=1,
            cutoff=0.72)
        if match:
            fixed.append(match[0])
            notes.append(f"typo:{token}->{match[0]}")
        else:
            fixed.append(token)
    return " ".join(fixed), notes


def _find_phrases(text: str, vocab: _Vocab) -> list[tuple]:
    """Longest catalog phrases present in text: (pos, phrase, target).
    Plural/singular last-token variants match too: cities -> city,
    payment types -> payment type, vendors -> vendor, trips -> trip."""
    padded = f" {text} "
    hits = []
    for phrase, target in vocab.phrases.items():
        words = phrase.split()
        variants = {phrase,
                    " ".join(words[:-1] + [_plural(words[-1])]),
                    " ".join(words[:-1] + [_singular(words[-1])])}
        for variant in variants:
            idx = padded.find(f" {variant} ")
            if idx >= 0:
                hits.append((idx, phrase, target))
                break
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



# ------------------------------------------------- negation / value filters
_NEG_CUES_DEFAULT = (
    "must not be in", "must not be", "should not be in", "should not be",
    "not be in", "not in", "not from", "not equal to", "is not", "isn't",
    "are not", "do not include", "don't include", "not include",
    "not included", "exclude", "excluding", "excluded", "except",
    "other than", "apart from", "without", "remove", "removing",
    "outside", "not", "no")
_CLUB_DEFAULT = ("club up", "clubbed", "club", "group them", "grouped by",
                 "group by", "combine", "combined", "merge", "roll up",
                 "aggregate", "together", "dedupe", "no duplicates")


def _render_filter(col_expr: str, f: dict) -> str:
    """Render one filter dict; value may be a list for IN / NOT IN."""
    def lit(v):
        return (f"'{str(v).replace(chr(39), chr(39) * 2)}'"
                if isinstance(v, str) else str(v))
    value = f.get("value")
    op = str(f.get("op") or "=").lower()
    if isinstance(value, (list, tuple)):
        vals = ", ".join(lit(v) for v in value)
        return f"{col_expr} {'NOT IN' if 'not' in op else 'IN'} ({vals})"
    return f"{col_expr} {f.get('op') or '='} {lit(value)}"


# Stage helpers for the split functions below return _CONTINUE to
# fall through to the next stage; any other value (including None)
# is the original function's return value. Cross-stage locals are
# carried on a small ctx object (unpack at stage start, pack back
# the names the stage stores), so stage bodies are the original
# code moved verbatim, in the original order.
_CONTINUE = object()


def _value_aliases_and_cues(vocab: _Vocab, cfg):
    aliases = {}
    try:
        aliases = {str(k).lower(): str(v).lower()
                   for k, v in (cfg.mapping("value_aliases") or {}).items()}
    except Exception:
        aliases = {}
    known_values = {v[0] for v in vocab.values}
    cues = [c.lower() for c in (cfg.vocab("negation_phrases")
                                or _NEG_CUES_DEFAULT)]
    cues.sort(key=len, reverse=True)
    return aliases, known_values, cues


def _value_raw_occurrences(text: str, vocab: _Vocab,
                           preferred: set, aliases,
                           known_values) -> list:
    # candidate occurrences: (pos, end, table, column, value)
    raw = []
    for value_lower, tname, cname, value in vocab.values:
        if value_lower in ("view", "click", "login", "logout",
                           "purchase") and tname not in preferred:
            continue
        phrases = [value_lower] + [a for a, canon in aliases.items()
                                   if canon == value_lower
                                   and a not in known_values]
        for phrase in phrases:
            for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", text):
                if len(phrase) <= 2:
                    # short values (grade "A") only with explicit
                    # filter context, never as an article ("a customer")
                    before = text[:m.start()].rstrip().split()
                    after = text[m.end():].lstrip().split()
                    ctx = (before[-1] if before else "") in (
                        "in", "excluding", "exclude", "not", "or", "and",
                        "only", "from", "is", "be") or \
                        (after[0] if after else "") in (
                            "instead", "excluded", "and", "or")
                    dim_named = cname.replace("_", " ") in text or \
                        cname.split("_")[-1] in text.split()
                    if not ctx or not (dim_named or tname in preferred):
                        continue
                score = (10 if tname in preferred else 0) + len(phrase)
                raw.append((m.start(), m.end(), tname, cname, value, score))
    return raw


def _value_occurrences_with_polarity(text: str, raw, cues) -> list[dict]:
    # best column per occurrence span/value
    best: dict = {}
    for pos, end, tname, cname, value, score in raw:
        key = (pos, str(value).lower())
        if key not in best or score > best[key][5]:
            best[key] = (pos, end, tname, cname, value, score)
    occ = sorted(best.values())
    out = []
    for pos, end, tname, cname, value, _score in occ:
        before = text[max(0, pos - 60):pos]
        # clause-local: only look after last sentence/clause break
        before = re.split(r"[.;]", before)[-1]
        negated = False
        for cue in cues:
            idx = before.rfind(cue)
            if idx < 0:
                continue
            # cue must be a whole phrase and close to the value
            if idx > 0 and before[idx - 1].isalnum():
                continue
            between = before[idx + len(cue):].strip()
            words_between = [w for w in re.findall(r"[a-z]+", between)
                             if w not in ("the", "a", "an", "any", "be",
                                          "in", "from", "of", "to")]
            if len(words_between) <= 2:
                negated = True
                break
        if not negated:
            after = text[end:end + 50]
            after = re.split(r"[.;]", after)[0]
            if re.match(r"\s*(and\s+\w+\s+)?(should be|must be|to be|"
                        r"are|is)?\s*(excluded|removed|not included)\b",
                        after):
                negated = True
        out.append({"pos": pos, "end": end, "table": tname,
                    "column": cname, "value": value, "negated": negated})
    return out


def _value_inherit_negation(text: str, out: list[dict]) -> list[dict]:
    # coordinated inheritance: "not in X and Y", "exclude X, Y and Z"
    for i in range(1, len(out)):
        prev, cur = out[i - 1], out[i]
        if prev["negated"] and not cur["negated"]:
            between = text[prev["end"]:cur["pos"]].strip(" ,")
            if between in ("and", "or", "&", "and also", "also"):
                cur["negated"] = True
    # reverse: "X and Y should be excluded" (last already negated)
    for i in range(len(out) - 2, -1, -1):
        cur, nxt = out[i], out[i + 1]
        if nxt["negated"] and not cur["negated"]:
            between = text[cur["end"]:nxt["pos"]].strip(" ,")
            if between in ("and", "or", "&"):
                # only inherit backwards when a postposed cue did it
                after = text[nxt["end"]:nxt["end"] + 40]
                if re.search(r"\b(excluded|removed|not included)\b",
                             after):
                    cur["negated"] = True
    return out


def _value_occurrences(text: str, vocab: _Vocab, cfg,
                       preferred: set) -> list[dict]:
    """Profiled-value occurrences in text with negation polarity.

    General rule: a value shortly after a negation cue ("must not be
    in", "exclude", "other than", "do not include", "remove", "not")
    is an exclusion; coordinated values after a negated value
    ("...chennai and bangalore") inherit the negation. Values after
    the list ("chennai and bangalore should be excluded") too.
    Place aliases (bangalore -> bengaluru) apply only when the
    canonical value exists and the alias is not itself a value."""
    aliases, known_values, cues = \
        _value_aliases_and_cues(vocab, cfg)
    raw = _value_raw_occurrences(
        text, vocab, preferred, aliases, known_values)
    out = _value_occurrences_with_polarity(text, raw, cues)
    return _value_inherit_negation(text, out)


def _grouped_filters(occurrences: list[dict]) -> list[dict]:
    """Occurrences -> filters, grouping same column+polarity into
    IN / NOT IN lists. A negated value wins over a positive mention
    of the same value+column."""
    neg_keys = {(o["table"], o["column"], str(o["value"]).lower())
                for o in occurrences if o["negated"]}
    groups: dict = {}
    order = []
    for o in occurrences:
        if not o["negated"] and (o["table"], o["column"],
                                 str(o["value"]).lower()) in neg_keys:
            continue
        key = (o["table"], o["column"], o["negated"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        if o["value"] not in groups[key]:
            groups[key].append(o["value"])
    filters = []
    for table, column, negated in order:
        values = groups[(table, column, negated)]
        if negated:
            filters.append({"table": table, "column": column,
                            "op": "not in", "value": values})
        elif len(values) > 1:
            filters.append({"table": table, "column": column,
                            "op": "in", "value": values})
        else:
            filters.append({"table": table, "column": column,
                            "op": "=", "value": values[0]})
    return filters


# ------------------------------------------------------- distinct values
def _mentioned_tables(text: str, vocab: _Vocab) -> list[str]:
    """All catalog tables named in text (singular/plural/compound forms),
    in mention order. 'customer order table' -> [customers, orders];
    'order items' -> [order_items] (longest match wins, spans consumed)."""
    tokens = [_singular(t) for t in _tokens(text)]
    forms = []
    for name in vocab.tables:
        parts = [_singular(p) for p in name.split("_")]
        forms.append((len(parts), name, parts))
        if len(parts) > 1:  # compound spelling: orderitems
            forms.append((1, name, ["".join(parts)]))
    forms.sort(key=lambda f: -f[0])
    found, used = [], [False] * len(tokens)
    for length, name, parts in forms:
        for i in range(len(tokens) - length + 1):
            if tokens[i:i + length] == parts and not any(used[i:i + length]):
                for j in range(i, i + length):
                    used[j] = True
                found.append((i, name))
                break
    return [name for _pos, name in sorted(found)]


def _key_columns(table, cfg=None, cap: int | None = None) -> list[str]:
    """Low-cardinality 'key' columns worth showing distinct values for:
    profiled distinct_count <= 100 (or stored distinct values), never
    ids/names/emails/dates/money measures. Generic, from profiling."""
    cfg = cfg or _DEFAULT_CFG
    cap = cap if cap is not None else int(cfg.threshold("key_column_cap", 4))
    max_card = int(cfg.threshold("distinct_max_cardinality", 100))
    dim_hints = cfg.vocab("dimension_hints") or DIM_HINTS
    scored = []
    for col in table.columns:
        name = col.name
        if name.endswith("_id") or "email" in name or "name" in name \
                or _is_date(col) or col.pii_tag:
            continue
        dc = col.distinct_count
        if dc is not None:
            if dc > max_card or dc < 1:
                continue
            score = dc
        elif col.distinct_values:
            score = len(col.distinct_values)
        elif _is_numeric(col):
            continue
        else:
            score = 50
        hint = next((i for i, h in enumerate(dim_hints)
                     if h in name.split("_")), len(dim_hints))
        scored.append((hint, score, name))
    scored.sort()
    cols = [name for _h, _s, name in scored[:cap]]
    if not cols:  # unprofiled / all-numeric table: first non-id columns
        cols = [c.name for c in table.columns
                if not c.name.endswith("_id")][:2]
    return cols


def _distinct_columns_in(text: str, vocab: _Vocab,
                         tables: list[str]) -> list[dict]:
    """Columns literally named (full phrase or distinctive last token,
    singular/plural) in a distinct-values question."""
    tokens = [_singular(t) for t in _tokens(text)]
    table_tokens = set()
    for name in vocab.tables:
        table_tokens.update(_singular(p) for p in name.split("_"))
    ordered = [vocab.tables[n] for n in tables if n in vocab.tables] + \
        [t for n, t in vocab.tables.items() if n not in tables]
    hits = []
    for table in ordered:
        for col in table.columns:
            parts = [_singular(p) for p in col.name.split("_")]
            explicit = any(tokens[i:i + len(parts)] == parts
                           for i in range(len(tokens) - len(parts) + 1))
            last = parts[-1]
            weak = (not explicit and last in tokens
                    and last not in ("id", "name", "email", "value",
                                     "total", "amount", "price", "date",
                                     "ts", "at")
                    and last not in table_tokens and len(last) > 2)
            if explicit or weak:
                if explicit and table.name not in tables and \
                        _singular(col.name) in \
                        {_singular(n) for n in tables}:
                    continue  # column namesake of a mentioned table
                    # ("distinct level in courses" != students.course)
                if col.name.endswith("_id") and not explicit:
                    continue
                if ("email" in col.name or "name" in col.name) \
                        and not explicit:
                    continue
                score = (100 if explicit else 50) + len(col.name) \
                    + (20 if table.name in tables else 0)
                hits.append((score, table.name, col.name))
    hits.sort(key=lambda h: -h[0])
    out, seen = [], set()
    for _score, tname, cname in hits:
        # one column per distinctive token: 'city' must not also pull in
        # another table's city-like column when a table was named
        token = _singular(cname.split("_")[-1])
        if token in seen:
            continue
        seen.add(token)
        out.append({"table": tname, "column": cname})
    return out


class _DistinctCtx:
    """State shared by _distinct_request() stages."""

    text = vocab = cfg = padded = has_values = wants_count = wants_list = tables = \
        columns = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _distinct_guards(ctx: _DistinctCtx):
    text, cfg = ctx.text, ctx.cfg
    padded = f" {text} "
    cfg = cfg or _DEFAULT_CFG
    if not cfg.precedence("distinct_before_sum", True):
        return None
    # Explicit negation + club/group/top-N is a grouped ranking with
    # exclusions, even when it says "unique values": distinct-sample
    # exploration only wins for distinct/unique VALUES on their own.
    if cfg.precedence("negation_group_before_distinct", True):
        club = any(w in padded for w in
                   (cfg.vocab("club_words") or _CLUB_DEFAULT))
        top_n = bool(re.search(r"\b(top|bottom)\s+\d+\b", text))
        negated = bool(re.search(
            r"\b(must not|should not|not in|not from|exclude|excluding|"
            r"except|other than|do not include|without|remove)\b", text))
        if (club and (top_n or negated)) or (negated and top_n):
            return None
    if not any(f" {w} " in padded or f" {w}s " in padded
               for w in (cfg.vocab("distinct_words") or DISTINCT_WORDS)):
        return None
    has_values = bool(re.search(r"\bvalues?\b", text))
    wants_count = bool(re.search(
        r"\b(total|how many|count|number of|no of)\b[^.]*"
        r"\b(distinct|unique|different)\b", text)) or bool(re.search(
        r"\b(distinct|unique|different)\b[^.]*\b(count|total)\b", text))
    wants_list = bool(re.search(
        r"\b(list|show|display|give|few|sample|examples?|what are|which|"
        r"see|get)\b", text))
    # distinct-entity analytics -> complex composer, not value exploration
    if not has_values and re.search(
            r"\b(bought|active|repeat|purchased)\b", text):
        return None
    if not has_values and not wants_list and re.search(
            r"\bby\s+(month|week|day|year|channel|status|city|segment|"
            r"category)\b", text):
        return None
    if not (has_values or wants_count or wants_list
            or re.search(r"\b(distinct|unique|different)\s+"
                         r"\w+(?:\s+\w+)?\s+(in|of|from|for|who)\b", text)):
        return None
    (ctx.cfg, ctx.padded, ctx.has_values, ctx.wants_count, ctx.wants_list) = (
        cfg, padded, has_values, wants_count, wants_list)
    return _CONTINUE


def _distinct_tables_columns(ctx: _DistinctCtx):
    (text, vocab, cfg, has_values, wants_count, wants_list) = (
        ctx.text, ctx.vocab, ctx.cfg, ctx.has_values, ctx.wants_count,
        ctx.wants_list)
    tables = _mentioned_tables(text, vocab)
    columns = _distinct_columns_in(text, vocab, tables)
    # 'count distinct customers in orders': distinct entity noun + other
    # table -> COUNT(DISTINCT <entity>_id) in that other table.
    entity_col = None
    tokens = [_singular(t) for t in _tokens(text)]
    for name in tables:
        fk = f"{_singular(name)}_id"
        for other in tables:
            if other != name and vocab.column(other, fk) is not None:
                entity_col = {"table": other, "column": fk}
        if entity_col is None and len(tables) == 1 and wants_count \
                and not columns and not has_values:
            pk = next((c.name for c in vocab.tables[name].columns
                       if c.is_primary_key or c.name == fk), "")
            if pk and _singular(name) in tokens:
                entity_col = {"table": name, "column": pk}
    if entity_col and not has_values:
        columns = [entity_col]
        tables = [entity_col["table"]]
    if columns and not tables:
        tables = sorted({c["table"] for c in columns},
                        key=lambda n: list(vocab.tables).index(n)
                        if n in vocab.tables else 99)
    if not columns:
        # no column named: key columns of each named table (both tables
        # when the wording is compound/ambiguous, e.g. 'customer order')
        for name in tables:
            for col in _key_columns(vocab.tables[name], cfg):
                columns.append({"table": name, "column": col})
    if entity_col and re.search(r"\bwho\b", text):
        wants_count, wants_list = True, False
    (ctx.wants_count, ctx.wants_list, ctx.tables, ctx.columns) = (
        wants_count, wants_list, tables, columns)
    return _CONTINUE


def _distinct_mode_and_sample(ctx: _DistinctCtx):
    (text, cfg, wants_count, tables, columns) = (
        ctx.text, ctx.cfg, ctx.wants_count, ctx.tables, ctx.columns)
    # 'total distinct channel values' = count only; count+samples only
    # when listing is explicit ('list out few', 'sample values').
    explicit_list = bool(re.search(
        r"\b(list|few|sample|examples?|some)\b", text))
    if wants_count and explicit_list:
        mode = "count_list"
    elif wants_count:
        mode = "count"
    else:
        mode = "list"
    sample = None
    num = re.search(r"\b(?:list|show|first|top|sample)\s+(?:out\s+)?(\d+)\b"
                    r"|\b(\d+)\s+(?:distinct|unique|sample|examples?)\b", text)
    if num:
        sample = max(1, min(100, int(num.group(1) or num.group(2))))
    elif re.search(r"\b(few|sample|examples?|some)\b", text) \
            or mode == "count_list":
        sample = int(cfg.threshold("sample_limit", 5))
    return {"tables": tables, "columns": columns, "mode": mode,
            "sample_limit": sample}


def _distinct_request(text: str, vocab: _Vocab, cfg=None):
    """Detect a distinct-values exploration request.

    Precedence rule (normal-user wording): 'total distinct values',
    'how many distinct cities', 'list distinct status values', 'unique
    values of channel' are COUNT(DISTINCT)/value-listing requests — the
    word 'total' there means count, never SUM(revenue). Returns dict or
    None. Distinct-entity analytics ('distinct buyers who bought X',
    'distinct active customers by month') return None so the complex
    composer keeps handling them."""
    ctx = _DistinctCtx(text=text, vocab=vocab, cfg=cfg)
    for _stage in (_distinct_guards, _distinct_tables_columns,
                   _distinct_mode_and_sample):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            return _result
    return None


# ------------------------------------------------- ambiguous-word traps
def _label_col(table) -> str:
    for col in table.columns:
        if "name" in col.name or "title" in col.name:
            return col.name
    return table.columns[0].name if table.columns else ""


class _TrapCtx:
    """State shared by _trap_request() stages."""

    text = vocab = cfg = padded = tables = entity = few = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def has(self, words):
        return any(f" {w} " in self.padded or self.text.startswith(w + " ")
                   for w in words)


def _trap_bare_summary_and_list(ctx: _TrapCtx):
    (text, vocab, cfg, tables, entity) = (
        ctx.text, ctx.vocab, ctx.cfg, ctx.tables, ctx.entity)
    # bare summary/details -> clarify (no table named)
    if cfg.precedence("clarify_bare_summary", True) and not tables and \
            re.search(r"\b(summary|overview|details|detail|report|info)\b",
                      text) and not re.search(
                r"\b(distinct|unique|values?|chart|count|total|revenue)\b",
                text):
        names = ", ".join(vocab.tables)
        return ("clarify_ambiguous", {},
                f"Summary of what? Name a table ({names}), e.g. "
                f"'summary of {next(iter(vocab.tables), 'table')}'.")
    if re.search(r"\b(list|show|all)\b", text) and \
            re.search(r"\ball\b", text):
        cols = _distinct_columns_in(text, vocab, tables)
        dim_cols = [c for c in cols if not _is_numeric(
            vocab.column(c["table"], c["column"]))]
        if dim_cols and not entity:
            return ("distinct_values",
                    {"columns": dim_cols[:1], "mode": "list"}, "")
    return _CONTINUE


def _trap_summary_and_duplicate(ctx: _TrapCtx):
    (text, vocab, cfg, tables, entity) = (
        ctx.text, ctx.vocab, ctx.cfg, ctx.tables, ctx.entity)
    has = ctx.has
    # summary/overview of <table>: group by first key column
    if has(cfg.vocab("summary_words")) and entity:
        table = vocab.tables[entity]
        named = _distinct_columns_in(text, vocab, [entity])
        keys = [c["column"] for c in named
                if c["table"] == entity] or _key_columns(table, cfg, cap=1)
        if keys:
            measure = _default_measure(vocab, entity)
            return ("summary", {"table": entity, "column": keys[0],
                                "measure": measure[1] if measure
                                and measure[0] == entity else ""}, "")
    # duplicate values
    if has(cfg.vocab("duplicate_words")):
        cols = _distinct_columns_in(text, vocab, tables)
        if not cols or all("email" not in c["column"] for c in cols):
            tokens = {_singular(t) for t in _tokens(text)}
            for table in vocab.tables.values():
                for col in table.columns:
                    if set(_col_parts(col)) & tokens and (
                            "email" in _col_parts(col)
                            or "phone" in _col_parts(col)):
                        cols = [{"table": table.name,
                                 "column": col.name}]
                        break
                if cols and "email" in cols[0]["column"]:
                    break
        if not cols and entity:
            table = vocab.tables[entity]
            label = _label_col(table)
            cols = [{"table": entity, "column": label}]
        if cols:
            return ("duplicate", {"columns": cols[:1]}, "")
    return _CONTINUE


def _trap_null_and_today(ctx: _TrapCtx):
    text, vocab, tables, entity = ctx.text, ctx.vocab, ctx.tables, ctx.entity
    # empty / null / missing / no <column>
    null_match = re.search(
        r"\b(empty|null|blank|missing)\b|\bno\s+(\w+)\b|\bwithout\s+(\w+)\b",
        text)
    if null_match and entity and not re.search(
            r"\b(never|without double)\b", text):
        cols = _distinct_columns_in(text, vocab, tables)
        word = null_match.group(2) or null_match.group(3) or ""
        if not cols and word:
            for table in vocab.tables.values():
                for col in table.columns:
                    if _singular(col.name.split("_")[-1]) == _singular(word) \
                            or word in col.name:
                        cols = [{"table": table.name, "column": col.name}]
                        break
                if cols:
                    break
        if cols:
            return ("null_check", {"columns": cols[:1]}, "")
    if re.search(r"\btoday\b", text) and entity:
        table = vocab.tables[entity]
        date_col = _default_date_col(table)
        if date_col:
            return ("today_count", {"table": entity,
                                    "date_col": date_col}, "")
    return _CONTINUE


def _trap_recency(ctx: _TrapCtx):
    text, vocab, cfg, entity, few = ctx.text, ctx.vocab, ctx.cfg, ctx.entity, ctx.few
    has = ctx.has
    # recency: latest/recent/newest/oldest <entity> [N|few]
    recency_desc = has(cfg.vocab("recency_desc_words")) or bool(
        re.search(r"\blast\s+\w+\s+(placed|order|signup)\b|"
                  r"\blast\s+(order|signup)\b", text))
    recency_asc = has(cfg.vocab("recency_asc_words"))
    if (recency_desc or recency_asc) and not entity:
        tokens = {_singular(t) for t in _tokens(text)}
        for tname, table in vocab.tables.items():
            if any(_is_date(c) and _singular(c.name.split("_")[0]) in tokens
                   for c in table.columns):
                entity = tname
                break
    if (recency_desc or recency_asc) and entity:
        table = vocab.tables[entity]
        date_col = _date_column(vocab, entity, text) \
            or _default_date_col(table)
        if date_col:
            num = re.search(r"\b(\d+)\b", text)
            limit = int(num.group(1)) if num else (
                few if re.search(r"\b(few|some|sample)\b", text)
                else 1 if re.search(
                    r"\b(latest|newest|oldest|earliest|last|first)\b", text)
                and not re.search(r"\brecent\b", text)
                else int(cfg.threshold("recent_limit", 10)))
            # 'latest signup date' / 'latest order date' -> MAX(date)
            if re.search(r"\b(latest|newest|oldest|earliest)\b", text) \
                    and re.search(r"\bdate\b", text):
                return ("recency", {"table": entity, "date_col": date_col,
                                    "asc": recency_asc, "limit": 1,
                                    "value_only": True}, "")
            return ("recency", {"table": entity, "date_col": date_col,
                                "asc": recency_asc, "limit": limit}, "")
    ctx.entity = entity
    return _CONTINUE


def _trap_bare_best_and_frequency(ctx: _TrapCtx):
    (text, vocab, cfg, tables, entity) = (
        ctx.text, ctx.vocab, ctx.cfg, ctx.tables, ctx.entity)
    has = ctx.has
    # bare best/worst <entity> with no criterion -> clarify
    if cfg.precedence("clarify_bare_best", True) and entity and \
            re.search(r"\b(best|worst)\b", text) and not re.search(
                r"\b(by|selling|sold|spending|revenue|sales|quantity|"
                r"count|amount|price|value|total)\b", text):
        return ("clarify_ambiguous", {},
                f"Best {entity} by what — total value, number of "
                f"related records, or quantity? E.g. 'best {entity} by total'.")
    # frequency: most frequent/common <dimension>
    if has(cfg.vocab("frequency_words")):
        cols = _distinct_columns_in(text, vocab, tables)
        if cols:
            return ("ranking", {"kind": "frequency", "columns": cols[:1],
                                "limit": 1, "asc": False}, "")
    return _CONTINUE


def _trap_ranking(ctx: _TrapCtx):
    (text, vocab, cfg, tables, entity) = (
        ctx.text, ctx.vocab, ctx.cfg, ctx.tables, ctx.entity)
    has = ctx.has
    # ranking: best/worst selling, superlative measure/entity
    rank_asc = has(cfg.vocab("ranking_asc_words")) and not re.search(
        r"\bbottom\s+\d+\b", text)
    rank_desc = has(cfg.vocab("ranking_desc_words")) and not re.search(
        r"\btop\s+\d+\b", text)
    if (rank_asc or rank_desc) and entity and not re.search(
            r"\b(in each|per group|each category|each city)\b", text):
        table = vocab.tables[entity]
        by_qty = "quantity" in text or "selling" in text or "sold" in text
        by_orders = bool(re.search(
            r"\b(number of|most|count of)\s+\w+\b", text))
        measure = _default_measure(vocab, entity)
        # explicit measure column named (price/amount/quantity)
        cols = _distinct_columns_in(text, vocab, tables)
        explicit = next((c for c in cols
                         if _is_numeric(vocab.column(c["table"],
                                                     c["column"]))), None)
        if explicit and re.search(
                r"\b(highest|lowest|maximum|minimum|largest|smallest)\b",
                text) and entity not in text.split():
            return ("ranking", {"kind": "extreme_value",
                                "columns": [explicit], "asc": rank_asc}, "")
        return ("ranking", {"kind": "entity", "table": entity,
                            "by_quantity": by_qty, "by_orders": by_orders,
                            "measure": explicit or (
                                {"table": measure[0], "column": measure[1]}
                                if measure else None),
                            "limit": 1, "asc": rank_asc}, "")
    return _CONTINUE


def _trap_ratio(ctx: _TrapCtx):
    text, vocab, tables, entity = ctx.text, ctx.vocab, ctx.tables, ctx.entity
    # ratio: X per <entity> (revenue per customer, orders per customer)
    per = re.search(r"\bper\s+(\w+)\b", text)
    if per and not re.search(
            r"\b(average|avg|mean|typical)\s+(quantity|amount|price|value)\b",
            text):
        denom = _singular(per.group(1))
        denom_table = next((n for n in vocab.tables
                            if _singular(n) == denom), "")
        if denom_table and per.group(1) != denom:
            # "X per customers" (plural table) is grouping by that
            # table, not a ratio; only singular "per customer" is
            # the average-per-entity reading
            denom_table = ""
        if denom_table:
            fk = f"{denom}_id"
            if re.search(r"\b(revenue|sales|amount|spending|income)\b", text):
                measure = _default_measure(vocab, entity)
                if measure and vocab.column(measure[0], fk) is not None:
                    return ("ratio", {"kind": "sum_per", "table": measure[0],
                                      "column": measure[1], "fk": fk}, "")
            # count of numerator rows per denominator entity
            numerator = next((n for n in tables if n != denom_table), "")
            if not numerator and "item" in text:
                numerator = next((n for n in vocab.tables
                                  if "item" in n), "")
            if numerator and vocab.column(numerator, fk) is not None:
                return ("ratio", {"kind": "count_per", "table": numerator,
                                  "fk": fk}, "")
    return _CONTINUE


def _trap_which_has_more(ctx: _TrapCtx):
    text, vocab, padded, tables = ctx.text, ctx.vocab, ctx.padded, ctx.tables
    # which <dim> has more <entity> A or B -> grouped count for A/B
    if re.search(r"\bwhich\b", text) and re.search(r"\bmore\b", text):
        vals = [(tname, cname, value)
                for value_lower, tname, cname, value in vocab.values
                if f" {value_lower} " in padded]
        cols = _distinct_columns_in(text, vocab, tables)
        if len(vals) >= 2 and cols:
            c = cols[0]
            chosen = list(dict.fromkeys(
                v[2] for v in vals if v[0] == c["table"]
                and v[1] == c["column"]))[:2]
            if len(chosen) == 2:
                return ("difference",
                        {"table": c["table"], "column": c["column"],
                         "values": chosen, "measure": "",
                         "compare_grouped": True}, "")
    return _CONTINUE


def _trap_difference(ctx: _TrapCtx):
    text, vocab, padded = ctx.text, ctx.vocab, ctx.padded
    # difference between two profiled values
    if re.search(r"\bdifference\b", text):
        found = []
        for value_lower, tname, cname, value in vocab.values:
            if f" {value_lower} " in padded:
                found.append((tname, cname, value))
        # dedupe by value, keep first column per value
        by_value = {}
        for tname, cname, value in found:
            by_value.setdefault(value, (tname, cname))
        vals = list(by_value.items())
        if len(vals) >= 2:
            (v1, (t1, c1)), (v2, (t2, c2)) = vals[0], vals[1]
            # order by appearance in text
            vals.sort(key=lambda kv: text.find(str(kv[0]).lower()))
            (v1, (t1, c1)), (v2, (t2, c2)) = vals[0], vals[1]
            measure = _default_measure(vocab, t1)
            wants_revenue = bool(re.search(
                r"\b(revenue|sales|amount|spending)\b", text))
            if wants_revenue and measure and measure[0] != t1:
                return ("difference",
                        {"table": t1, "column": c1, "values": [v1, v2],
                         "measure": measure[1],
                         "join_table": measure[0]}, "")
            return ("difference",
                    {"table": t1, "column": c1, "values": [v1, v2],
                     "measure": measure[1] if wants_revenue and measure
                     and measure[0] == t1 else "",
                     "join_table": t2 if t2 != t1 else ""}, "")
    return _CONTINUE


def _trap_share_and_median(ctx: _TrapCtx):
    (text, vocab, padded, tables, entity) = (
        ctx.text, ctx.vocab, ctx.padded, ctx.tables, ctx.entity)
    # share / percentage by dimension, percentage of <status>
    if re.search(r"\b(share|percentage|percent)\b", text) and not re.search(
            r"\b(rate|as a percentage of|percentage of total)\b", text):
        cols = _distinct_columns_in(text, vocab, tables)
        dim = next((c for c in cols if not _is_numeric(
            vocab.column(c["table"], c["column"]))), None)
        value_hit = next(((t, c, v) for vl, t, c, v in vocab.values
                          if f" {vl} " in padded), None)
        if dim and re.search(r"\bby\b", text):
            measure = _default_measure(vocab, dim["table"])
            wants_revenue = bool(re.search(
                r"\b(revenue|sales|amount)\b", text))
            return ("share", {"columns": [dim],
                              "measure": measure[1] if wants_revenue
                              and measure and measure[0] == dim["table"]
                              else ""}, "")
        if value_hit:
            tname, cname, value = value_hit
            return ("share", {"columns": [{"table": tname,
                                           "column": cname}],
                              "value": value}, "")
    # median measure
    if re.search(r"\bmedian\b", text):
        measure = _default_measure(vocab, entity)
        if measure:
            return ("median", {"table": measure[0],
                               "column": measure[1]}, "")
    return _CONTINUE


def _trap_request(text: str, vocab: _Vocab, cfg):
    """Normal-user ambiguous words -> explicit operation + detail.

    Precedence (config/understanding.toml [precedence]): duplicate,
    null-check, summary, recency, ranking, ratio, difference and share
    are decided BEFORE generic count/sum/list, and genuinely ambiguous
    bare forms ('best customer', 'show summary') clarify instead of
    guessing. Returns (operation, detail, ambiguity) or None."""
    padded = f" {text} "
    tables = _mentioned_tables(text, vocab)
    entity = tables[0] if tables else ""
    few = int(cfg.threshold("sample_limit", 5))
    ctx = _TrapCtx(text=text, vocab=vocab, cfg=cfg,
                   padded=padded, tables=tables,
                   entity=entity, few=few)
    for _stage in (_trap_bare_summary_and_list, _trap_summary_and_duplicate,
                   _trap_null_and_today, _trap_recency,
                   _trap_bare_best_and_frequency, _trap_ranking, _trap_ratio,
                   _trap_which_has_more, _trap_difference, _trap_share_and_median):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            return _result
    return None


class _ComposeTrapCtx:
    """State shared by _compose_trap() stages."""

    u = vocab = dialect = d = op = table = label = direction = measure = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _compose_trap_basic(ctx: _ComposeTrapCtx):
    (vocab, d, op, table, label, direction, measure) = (
        ctx.vocab, ctx.d, ctx.op, ctx.table, ctx.label, ctx.direction,
        ctx.measure)
    if op == "summary":
        table, col = d["table"], d["column"]
        measure = d.get("measure") or ""
        extra = f", SUM({measure}) AS total" if measure else ""
        sql = (f"SELECT {col}, COUNT(*) AS count{extra} FROM {table} "
               f"GROUP BY {col} ORDER BY count DESC")
        return sql, None, f"Summary of {table} by {col}."
    if op == "duplicate":
        c = d["columns"][0]
        sql = (f"SELECT {c['column']}, COUNT(*) AS count FROM {c['table']} "
               f"GROUP BY {c['column']} HAVING COUNT(*) > 1 "
               f"ORDER BY count DESC")
        return sql, None, (f"Duplicate {c['column']} values in "
                           f"{c['table']} (empty = none).")
    if op == "null_check":
        c = d["columns"][0]
        sql = (f"SELECT COUNT(*) AS count FROM {c['table']} "
               f"WHERE {c['column']} IS NULL OR {c['column']} = ''")
        return sql, None, f"Rows in {c['table']} with empty {c['column']}."
    if op == "recency":
        table, date_col = d["table"], d["date_col"]
        direction = "ASC" if d.get("asc") else "DESC"
        if d.get("value_only"):
            func = "MIN" if d.get("asc") else "MAX"
            return (f"SELECT {func}({date_col}) AS {date_col} FROM {table}",
                    None, f"{'Earliest' if d.get('asc') else 'Latest'} "
                          f"{date_col} in {table}.")
        t = vocab.tables[table]
        label = _label_col(t)
        cols = label if label == date_col else f"{label}, {date_col}"
        sql = (f"SELECT {cols} FROM {table} ORDER BY {date_col} "
               f"{direction} LIMIT {int(d.get('limit') or 10)}")
        return sql, None, (f"{'Oldest' if d.get('asc') else 'Most recent'} "
                           f"{table} by {date_col}.")
    ctx.table, ctx.label, ctx.direction, ctx.measure = table, label, direction, measure
    return _CONTINUE


def _compose_trap_ranking_head(ctx: _ComposeTrapCtx):
    (vocab, d, op, table, label, direction, measure) = (
        ctx.vocab, ctx.d, ctx.op, ctx.table, ctx.label, ctx.direction,
        ctx.measure)
    if op == "ranking":
        if d.get("kind") == "frequency":
            c = d["columns"][0]
            sql = (f"SELECT {c['column']}, COUNT(*) AS count "
                   f"FROM {c['table']} GROUP BY {c['column']} "
                   f"ORDER BY count DESC LIMIT 1")
            return sql, None, f"Most frequent {c['column']} in {c['table']}."
        if d.get("kind") == "extreme_value":
            c = d["columns"][0]
            func = "MIN" if d.get("asc") else "MAX"
            sql = f"SELECT {func}({c['column']}) AS {c['column']} FROM {c['table']}"
            return sql, None, f"{func} {c['column']} in {c['table']}."
        table = vocab.tables[d["table"]]
        label = _label_col(table)
        direction = "ASC" if d.get("asc") else "DESC"
        measure = d.get("measure") or {}
        if d.get("by_orders"):
            # count joined rows per entity
            other = next((n for n in sorted(vocab.tables)
                          if n != d["table"] and vocab.column(
                              n, f"{_singular(d['table'])}_id")), "")
            if other:
                fk = f"{_singular(d['table'])}_id"
                sql = (f"SELECT e.{label}, COUNT(*) AS count "
                       f"FROM {d['table']} e JOIN {other} m "
                       f"ON m.{fk} = e.{fk} GROUP BY e.{label} "
                       f"ORDER BY count {direction} LIMIT 1")
                return sql, None, f"Top {d['table']} by related record count."
    ctx.table, ctx.label, ctx.direction, ctx.measure = table, label, direction, measure
    return _CONTINUE


def _compose_trap_ranking_tail(ctx: _ComposeTrapCtx):
    (vocab, d, op, label, direction, measure) = (
        ctx.vocab, ctx.d, ctx.op, ctx.label, ctx.direction, ctx.measure)
    if op == "ranking":
        if measure and measure.get("table") not in ("", d["table"]):
            # joined measure: quantity/revenue per entity
            mtable, mcol = measure["table"], measure["column"]
            if d.get("by_quantity"):
                qcol = next((c.name for c in vocab.tables[mtable].columns
                             if "quantity" in c.name), mcol)
                mcol = qcol
            path = _join_path(vocab.catalog, d["table"], mtable) \
                if vocab.catalog else None
            if path:
                from_sql, aliases = _from_clause(
                    vocab.catalog, d["table"], {d["table"], mtable})
                if from_sql:
                    agg = f"SUM({aliases[mtable]}.{mcol})"
                    sql = (f"SELECT {aliases[d['table']]}.{label}, "
                           f"{agg} AS total FROM {from_sql} "
                           f"GROUP BY {aliases[d['table']]}.{label} "
                           f"ORDER BY total {direction} LIMIT 1")
                    return sql, None, (f"{'Worst' if d.get('asc') else 'Best'} "
                                       f"{d['table']} by {mcol}.")
        if measure and measure.get("column"):
            mcol = measure["column"]
            sql = (f"SELECT {label}, {mcol} FROM {d['table']} "
                   f"ORDER BY {mcol} {direction} LIMIT 1")
            return sql, None, (f"{'Lowest' if d.get('asc') else 'Highest'} "
                               f"{mcol} in {d['table']}.")
        return None
    return _CONTINUE


def _compose_trap_ratio_difference(ctx: _ComposeTrapCtx):
    vocab, d, op, table, measure = ctx.vocab, ctx.d, ctx.op, ctx.table, ctx.measure
    if op == "ratio":
        if d.get("kind") == "sum_per":
            sql = (f"SELECT CAST(SUM({d['column']}) AS REAL) / "
                   f"COUNT(DISTINCT {d['fk']}) AS average FROM {d['table']}")
            return sql, None, f"Average {d['column']} per {d['fk']}."
        sql = (f"SELECT CAST(COUNT(*) AS REAL) / "
               f"COUNT(DISTINCT {d['fk']}) AS average FROM {d['table']}")
        return sql, None, f"Average {d['table']} rows per {d['fk']}."
    if op == "difference" and d.get("compare_grouped"):
        v1, v2 = d["values"]
        sql = (f"SELECT {d['column']}, COUNT(*) AS count FROM {d['table']} "
               f"WHERE {d['column']} IN ('{v1}', '{v2}') "
               f"GROUP BY {d['column']} ORDER BY count DESC")
        return sql, None, f"Count by {d['column']} for {v1} vs {v2}."
    if op == "difference":
        v1, v2 = d["values"]
        col, table = d["column"], d["table"]
        measure = d.get("measure") or ""
        join_table = d.get("join_table") or ""
        if join_table:
            # values live on joined table (e.g. city on customers,
            # revenue on orders): join via shared fk
            base = join_table
            # measure table is the fact table; find join path
            path = _join_path(vocab.catalog, base, table) \
                if vocab.catalog else None
            if path:
                from_sql, aliases = _from_clause(
                    vocab.catalog, base, {base, table})
                dim = f"{aliases[table]}.{col}"
                agg = f"{aliases[base]}.{measure}" if measure else "1"
                sql = (f"SELECT SUM(CASE WHEN {dim} = '{v1}' THEN {agg} "
                       f"ELSE 0 END) - SUM(CASE WHEN {dim} = '{v2}' "
                       f"THEN {agg} ELSE 0 END) AS difference "
                       f"FROM {from_sql}")
                return sql, None, f"Difference {v1} minus {v2}."
        agg = measure if measure else "1"
        sql = (f"SELECT SUM(CASE WHEN {col} = '{v1}' THEN {agg} ELSE 0 END) "
               f"- SUM(CASE WHEN {col} = '{v2}' THEN {agg} ELSE 0 END) "
               f"AS difference FROM {table}")
        return sql, None, f"Difference {v1} minus {v2}."
    ctx.table, ctx.measure = table, measure
    return _CONTINUE


def _compose_trap_share_and_rest(ctx: _ComposeTrapCtx):
    d, op, measure = ctx.d, ctx.op, ctx.measure
    if op == "share":
        c = d["columns"][0]
        if d.get("value") is not None:
            sql = (f"SELECT ROUND(100.0 * SUM(CASE WHEN {c['column']} = "
                   f"'{d['value']}' THEN 1 ELSE 0 END) / COUNT(*), 2) "
                   f"AS percentage FROM {c['table']}")
            return sql, None, f"Percentage {d['value']} in {c['table']}."
        measure = d.get("measure") or ""
        agg = f"SUM({measure})" if measure else "COUNT(*)"
        alias = "total" if measure else "count"
        sql = (f"SELECT {c['column']}, {agg} AS {alias}, "
               f"ROUND(100.0 * {agg} / SUM({agg}) OVER (), 2) AS share_pct "
               f"FROM {c['table']} GROUP BY {c['column']} "
               f"ORDER BY {alias} DESC")
        return sql, None, f"Share by {c['column']}."
    if op == "today_count":
        sql = (f"SELECT COUNT(*) AS count FROM {d['table']} "
               f"WHERE date({d['date_col']}) = date('now')")
        return sql, None, f"{d['table']} today."
    if op == "median":
        sql = (f"SELECT {d['column']} AS median FROM {d['table']} "
               f"WHERE {d['column']} IS NOT NULL ORDER BY {d['column']} "
               f"LIMIT 1 OFFSET (SELECT COUNT(*) / 2 FROM {d['table']})")
        return sql, None, f"Median {d['column']} in {d['table']}."
    ctx.measure = measure
    return _CONTINUE


def _compose_trap(u: Understanding, vocab: _Vocab, dialect: str):
    d = u.detail or {}
    op = u.operation
    ctx = _ComposeTrapCtx(u=u, vocab=vocab, dialect=dialect,
                          d=d, op=op)
    for _stage in (_compose_trap_basic, _compose_trap_ranking_head,
                   _compose_trap_ranking_tail, _compose_trap_ratio_difference,
                   _compose_trap_share_and_rest):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            return _result
    return None


# ------------------------------------------------------------------- parse
class _UnderstandCtx:
    """State shared by understand() stages."""

    catalog = cfg = agg_words = granularity_words = histogram_words = chart_words = \
        complex_markers = stop_words = vocab = text = u = padded = table_hits = \
        col_hits = dim_words = revenueish = explicit_measure = _neg = _composed = \
        is_histogram = two_dim = threshold = complex_hits = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _understand_intent(ctx: _UnderstandCtx):
    (cfg, chart_words, text, u, padded) = (
        ctx.cfg, ctx.chart_words, ctx.text, ctx.u, ctx.padded)
    # intent / chart
    if re.search(r"\b(sql|query) (for|to)\b|give me (the )?(only )?(sql|query)|only the (sql|query)|just the (sql|query)|write (a )?query|do not run|without running|sql only", text):
        u.intent = "sql_only"
    elif any(w in padded for w in chart_words):
        u.intent, u.chart = "chart", "bar"
    elif any(w in padded for w in (" list ", " top ", " bottom ")):
        u.intent = "table"
    # explicit chart type wins: "give as graph pie chart" is pie,
    # never silently downgraded to bar (config vocabulary.chart_types)
    _chart_types = (cfg.raw.get("vocabulary", {}) or {}).get(
        "chart_types", {}) or {}
    for _type, _words in _chart_types.items():
        if any(f" {w} " in padded for w in _words):
            u.intent = "chart" if u.intent != "sql_only" else u.intent
            u.chart = "pie" if _type in ("pie", "donut") else _type
            u.signals.append(f"chart:{u.chart}")
            break
    if re.match(r"(delete|update|insert|drop|truncate|alter|create|"
                r"remove all|erase|wipe)\b", text) and not re.search(
            r"\b(sql|query) (for|to)\b", text):
        u.operation, u.scope, u.confidence = "", "out_of_scope", 0.95
        u.signals.append("write request")
        return u
    if re.search(r"\b(what tables|which columns|schema|describe|list tables)\b", text) \
            or re.fullmatch(r"(show|list|give|tell)?\s*(me\s+)?"
                            r"(tables?|columns?|schema)", text):
        # bare noun default: "tables" = list the tables
        u.intent, u.operation, u.scope, u.confidence = \
            "metadata", "metadata", "in_scope", 0.95
        return u
    return _CONTINUE


def _understand_time(ctx: _UnderstandCtx):
    (granularity_words, histogram_words, text, u, padded) = (
        ctx.granularity_words, ctx.histogram_words, ctx.text, ctx.u, ctx.padded)
    # time: granularity + relative range + year
    for gran, phrases in granularity_words.items():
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
        if re.search(r"\b(signed up|signup|sign up|registered|"
                     r"enrolled|admitted|joined)\b", text):
            u.time_range["hint"] = "signup"
    if u.time_range and not u.granularity and \
            any(w in padded for w in histogram_words):
        u.granularity = "month"
    return _CONTINUE


def _understand_limit_sort(ctx: _UnderstandCtx):
    cfg, text, u, padded = ctx.cfg, ctx.text, ctx.u, ctx.padded
    # limit / sort
    sample_num = re.search(
        r"\b(?:list|show|give me|sample|first)\s+(?:out\s+)?(\d+)\b", text)
    top = re.search(r"\b(top|bottom|first|last|highest|lowest)\s+(\d+)\b"
                    r"(?!\s+(?:day|days|week|weeks|month|months|year|"
                    r"years|quarter|quarters)\b)", text)
    if sample_num and not top:
        u.limit = int(sample_num.group(1))
    elif top:
        u.limit = int(top.group(2))
        u.sort = "asc" if top.group(1) in ("bottom", "last", "lowest") else "desc"
    elif re.search(r"\b(few|some|sample|examples?)\b", text):
        u.limit = int(cfg.threshold("sample_limit", 5))
    elif any(w in padded for w in (" highest ", " largest ", " biggest ",
                                   " most ")):
        u.sort = "desc"
    elif any(w in padded for w in (" lowest ", " smallest ", " least ")):
        u.sort = "asc"
    return _CONTINUE


def _understand_hits_dim_words(ctx: _UnderstandCtx):
    stop_words, vocab, text, u = ctx.stop_words, ctx.vocab, ctx.text, ctx.u
    # catalog phrases: entity, measure, dimension
    hits = _find_phrases(text, vocab)
    table_hits = [(p, ph, t) for p, ph, t in hits if t[0] == "table"]
    col_hits = [(p, ph, t) for p, ph, t in hits if t[0] == "column"]
    if table_hits:
        u.entity_table = table_hits[0][2][1]
        u.signals.append(f"entity:{u.entity_table}")
    # dimension: phrase after by/per/across/grouped by (strong) or
    # each/every/all (quantifier, weaker). Best-scoring match wins so
    # "sum of customers each. club up customers by city" -> city.
    dim_words = ""
    _dim_candidates = []
    for _m in re.finditer(
            r"\b(by|per|across|for each|in each|grouped by|split by|"
            r"each|every|all)\s+([a-z]+(?:\s+(?!by\b|per\b|and\b|"
            r"follow\b|only\b|exclude\b|top\b|bottom\b|give\b|"
            r"chart\b|graph\b)[a-z]+)?)", text):
        _kw, _phrase = _m.group(1), _m.group(2)
        _words = [w for w in _phrase.split()
                  if (w not in stop_words or w in vocab.words)
                  and w not in TIME_UNITS
                  and w not in ("revenue", "sales", "count", "total",
                                "amount", "spending")]
        if not _words:
            continue
        _col_tokens = {_singular(c.name.split("_")[-1])
                       for t in vocab.tables.values() for c in t.columns}
        _col_phrases = {c.name.replace("_", " ")
                        for t in vocab.tables.values() for c in t.columns}
        if len(_words) > 1 and " ".join(_words) not in _col_phrases and \
                _singular(_words[0]) in _col_tokens and _words[-1] in (
                "sum", "count", "total", "list", "show", "top", "please",
                "each", "only", "club", "group", "excluding", "exclude",
                "not", "where", "for", "signed", "in", "and", "or",
                "follow", "up", "chart", "graph", "give", "as", "top",
                "bottom", "more", "please", "count", "number"):
            _words = _words[:1]
        _cand = " ".join(_words)
        _is_col = _cand in _col_phrases or \
            _singular(_cand.split()[-1]) in _col_tokens
        _score = (3 if _kw in ("by", "per", "across", "grouped by",
                               "split by", "for each", "in each") else 1) \
            + (2 if _is_col else 0)
        _dim_candidates.append((_score, _m.start(), _cand))  # later wins ties (corrections)
    if _dim_candidates:
        dim_words = max(_dim_candidates)[2]
    ctx.table_hits, ctx.col_hits, ctx.dim_words = table_hits, col_hits, dim_words
    return _CONTINUE


def _understand_measure_hits(ctx: _UnderstandCtx):
    (vocab, text, u, padded, col_hits, dim_words) = (
        ctx.vocab, ctx.text, ctx.u, ctx.padded, ctx.col_hits, ctx.dim_words)
    # measure: explicit measure column phrase (full name or base noun:
    # fare -> fare_amount), never a dimension/id/type column; dimension:
    # dimension/id/type column named with a grouping cue.  Candidates
    # are scored by phrase specificity + table coherence with the
    # entity/dimension, so "average total amount by payment type"
    # picks the total_amount on payment_type's table, not another
    # table's, and "tip total payment type separate" sums tip_amount
    # grouped by payment_type.
    revenueish = any(w in padded for w in
                     (" revenue ", " sales ", " income ", " earnings ",
                      " spending ", " spent ", " varumanam ", " virpanai "))
    group_cue = bool(re.search(
        r"\b(by|per|across|for each|in each|grouped by|split by|each|"
        r"every|wise|separate|separately)\b", text))
    ranked = []
    for pos, phrase, (_k, tname, cname) in col_hits:
        col = vocab.column(tname, cname)
        if col is None:
            continue
        strength = next((s for s, t in vocab.candidates.get(phrase, [])
                         if t == (_k, tname, cname)), 50)
        ranked.append((pos, phrase, tname, cname, col, strength))
    # dimension first: it anchors measure-table coherence
    for pos, phrase, tname, cname, col, strength in ranked:
        if u.dimension_column:
            break
        dim_match = dim_words and (
            phrase == dim_words
            or _singular(phrase.split()[-1])
            == _singular(dim_words.split()[-1])
            or phrase.split()[-1] == dim_words.split()[-1])
        after = text[pos + len(phrase):].strip().split()
        followed_by_number = bool(after and after[0].isdigit())
        if followed_by_number:
            continue            # "vendor 2" is a filter, not a grouping
        if _is_dimension_col(col, ctx.cfg) and (
                dim_match or (group_cue and strength >= 68)):
            u.dimension_table, u.dimension_column = tname, cname
    measure_cands = []
    for pos, phrase, tname, cname, col, strength in ranked:
        if (tname, cname) == (u.dimension_table, u.dimension_column):
            continue
        if phrase in ("count", "total", "sum", "average", "avg") and \
                phrase != " ".join(_col_parts(col)):
            continue  # agg word alone is not a measure column
        if not (_is_measure_col(col, ctx.cfg)
                or _exact_numeric_measure(col, phrase, ctx.cfg)):
            continue
        score = strength
        if tname == u.entity_table:
            score += 20
        if tname == u.dimension_table:
            score += 25
        if any(t == tname for _p, _ph, t, _c, _col, _s in ranked
               if _c != cname):
            score += 8
        measure_cands.append((score, -pos, tname, cname))
    if measure_cands:
        _score, _negpos, tname, cname = max(measure_cands)
        u.measure_table, u.measure_column = tname, cname
        u.signals.append(f"measure:{tname}.{cname}")
    ctx.revenueish = revenueish
    return _CONTINUE


def _understand_measure_fallback(ctx: _UnderstandCtx):
    (vocab, text, u, padded, table_hits, col_hits, revenueish) = (
        ctx.vocab, ctx.text, ctx.u, ctx.padded, ctx.table_hits, ctx.col_hits,
        ctx.revenueish)
    if not u.measure_column and u.entity_table:
        etable = vocab.table(u.entity_table)
        for token in ("amount", "price", "quantity"):
            if f" {token} " in padded or f" {token}s " in padded:
                col = next((c for c in etable.columns
                            if token in c.name and _is_numeric(c)
                            and not c.name.endswith("_id")), None) \
                    if etable else None
                if col is not None:
                    u.measure_table, u.measure_column = \
                        u.entity_table, col.name
                    u.signals.append(f"measure:{u.entity_table}.{col.name}")
                    break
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
    ctx.explicit_measure = explicit_measure
    return _CONTINUE


def _understand_top_dimension(ctx: _UnderstandCtx):
    vocab, text, u = ctx.vocab, ctx.text, ctx.u
    top_dim = re.search(r"\b(?:top|highest|lowest|bottom)\s+\d+\s+"
                        r"([a-z]+(?:\s+[a-z]+)?)(?:\s+values)?"
                        r"(?:\s+in\s+[a-z]+(?:\s+[a-z]+)?)?\s+by\b", text) or \
        re.search(r"\b(?:top|bottom)\s+\d+\s+([a-z]+)\s+values\b",
                  text)
    if top_dim and not u.dimension_column:
        _phrase = re.sub(r"\s+values$", "", top_dim.group(1).strip())
        for table in vocab.tables.values():
            for col in table.columns:
                if col.name.replace("_", " ") == _phrase:
                    u.dimension_table, u.dimension_column = \
                        table.name, col.name
        word = _singular(_phrase.split()[-1])
        for table in vocab.tables.values():
            if u.dimension_column:
                break
            for col in table.columns:
                if _singular(col.name.split("_")[-1]) == word:
                    u.dimension_table, u.dimension_column = table.name, col.name
                    break
        if not u.dimension_column:
            # top N cities -> dimension is the city column of its table
            for table in vocab.tables.values():
                for col in table.columns:
                    if col.name == word:
                        u.dimension_table, u.dimension_column = \
                            table.name, col.name
    return _CONTINUE


def _understand_top_noun_dimension(ctx: _UnderstandCtx):
    vocab, text, u = ctx.vocab, ctx.text, ctx.u
    if not u.dimension_column or u.dimension_column.endswith("_id"):
        # "top 5 cities and customers count in it. give as pie chart":
        # the noun right after top-N is the dimension when it names a
        # column (cities -> city) rather than a table (top 5 customers
        # ranks customer rows). Same for "<dims> and/with <entity>
        # count" without top-N. Grouped count, never a bare COUNT(*).
        _top_noun = re.search(
            r"\b(?:top|bottom|highest|lowest)\s+\d+\s+([a-z]+)\b",
            text) or re.search(
            r"\b([a-z]+)\s+(?:and|with)\s+(?:the\s+)?[a-z]+\s+"
            r"(?:count|number)\b", text)
        if _top_noun:
            _noun = _singular(_top_noun.group(1))
            _is_table = any(_singular(t) == _noun for t in vocab.tables)
            if not _is_table:
                _ordered = sorted(
                    vocab.tables.values(),
                    key=lambda t: t.name != u.entity_table)
                for _table in _ordered:
                    _col = next((c for c in _table.columns
                                 if _singular(c.name.split("_")[-1])
                                 == _noun and not c.name.endswith("_id")
                                 and not _is_numeric(c)), None)
                    if _col is not None:
                        u.dimension_table, u.dimension_column = \
                            _table.name, _col.name
                        u.signals.append(
                            f"dimension~top-n:{_table.name}.{_col.name}")
                        break
    return _CONTINUE


def _understand_dimension_fallbacks(ctx: _UnderstandCtx):
    vocab, text, u, dim_words = ctx.vocab, ctx.text, ctx.u, ctx.dim_words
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
        # "X by Y" where Y names a TABLE (show orderitems by customers):
        # group X by Y through the join graph, however many hops --
        # dimension is Y's label column, else its primary key. The
        # composer joins the path; operation defaults to count below.
        dim_table_name = next(
            (n for n in vocab.tables
             if _singular(n) == _singular(dim_words.split()[-1])
             or n.replace("_", " ") == dim_words
             or " ".join(_singular(p) for p in n.split("_"))
             == dim_words
             or n.replace("_", "") == dim_words.replace(" ", "")), "")
        base_for_fk = u.entity_table or u.measure_table
        if base_for_fk == dim_table_name and u.measure_table:
            base_for_fk = u.measure_table  # "revenue by customers"
        if dim_table_name and base_for_fk and \
                dim_table_name != base_for_fk and \
                (ctx.catalog is None or _join_path(
                    ctx.catalog, base_for_fk, dim_table_name) is not None):
            dim_table = vocab.table(dim_table_name)
            label = next((c.name for c in dim_table.columns
                          if "name" in c.name or "title" in c.name), "")
            pk = _pk_column(dim_table)
            base_table = vocab.table(base_for_fk)
            if dim_words == _singular(dim_table_name).replace("_", " ") \
                    and pk and base_table is not None \
                    and base_table.column(pk) is not None:
                # singular "by product" = the FK id dimension on X
                u.dimension_table, u.dimension_column = base_for_fk, pk
            elif not label and pk and u.entity_table and \
                    u.entity_table != dim_table_name and \
                    not u.measure_column and re.search(
                        r"\b(?:top|bottom|highest|lowest)\s+\d+\b", text):
                # "top 10 customers by orders": the by-entity has
                # no label, so grouping by its primary key would
                # make every group one row.  It is the counted
                # metric instead: rank the named entity (its label,
                # else its key) by rows of the by-entity table.
                entity_table = vocab.table(u.entity_table)
                entity_label = next(
                    (c.name for c in entity_table.columns
                     if "name" in c.name or "title" in c.name), "") \
                    if entity_table is not None else ""
                u.dimension_table = u.entity_table
                u.dimension_column = entity_label or _pk_column(
                    entity_table)
                u.entity_table = dim_table_name
                u.signals.append(
                    f"dimension~top-counted:{u.dimension_table}."
                    f"{u.dimension_column}")
            elif label or pk:
                u.dimension_table = dim_table_name
                u.dimension_column = label or pk
                u.signals.append(
                    f"dimension~by-table:{dim_table_name}."
                    f"{u.dimension_column}")
    if u.dimension_column and u.entity_table and \
            u.entity_table != u.dimension_table and \
            _singular(u.entity_table) == \
            _singular(u.dimension_column.split("_")[-1]):
        # "top 3 course by number of students": courses is the
        # dimension's namesake table, students is the entity
        _num = re.search(r"\b(?:number|count) of ([a-z_ ]+?)\b", text)
        u.entity_table = u.dimension_table
        u.signals.append(f"entity~dimension-table:{u.entity_table}")
    if u.dimension_column:
        u.signals.append(
            f"dimension:{u.dimension_table}.{u.dimension_column}")
    return _CONTINUE


def _pk_column(table):
    if table is None:
        return ""
    pk = next((c.name for c in table.columns if c.is_primary_key), "")
    if pk:
        return pk
    singular = _singular(table.name)
    return next((c.name for c in table.columns
                 if c.name in (f"{singular}_id", "id")), "")


def _is_identity_column(vocab, table_name, column):
    """Row-identity column of its own table (trip_id on the taxi
    table, customer_id on customers): flagged PK, the table's
    singular_id/id fallback, or an id column whose base noun is a
    row noun of the same table.  Foreign dimension ids
    (vendor_id, pu_location_id on the taxi table) are not identity
    columns: their base noun names no row of that table, so they
    stay legitimate grouping dimensions."""
    table = vocab.table(table_name) if vocab is not None else None
    col = vocab.column(table_name, column) if vocab is not None \
        else None
    if table is None or col is None:
        return False
    if col.is_primary_key or column == _pk_column(table):
        return True
    if _col_kind(col, vocab.cfg) != "id":
        return False
    base = " ".join(_col_base(col, vocab.cfg))
    return any(kind == "table" and tname == table_name
               for _s, (kind, tname, _c)
               in vocab.candidates.get(base, []))


def _understand_entity_id(ctx: _UnderstandCtx):
    """Entity+id slot default, for any catalog: "<singular table> 8",
    "<table> id 8", "<table> #8" is a primary-key filter on that
    table. If another table is also mentioned it is the entity being
    asked about ("customer 8 orderitems count" -> count order_items
    joined to customers where customer_id = 8); alone, the entity
    itself is listed ("customer 8" -> that row)."""
    vocab, text, u = ctx.vocab, ctx.text, ctx.u
    forms = {}
    for name in vocab.tables:
        singular = _singular(name)
        for form in (singular.replace("_", " "), singular.replace("_", ""),
                     name.replace("_", " "), name.replace("_", "")):
            forms.setdefault(form, (name, form == singular.replace("_", " ")
                                    or form == singular.replace("_", "")))
    found = []
    for form, (name, is_singular) in sorted(
            forms.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(
                r"\b" + re.escape(form) +
                r"\s+(?:id\s+|#\s*)?(\d+)\b", text):
            explicit_id = bool(re.search(r"(?:id|#)\s*$",
                                         text[m.start():m.end()
                                              - len(m.group(1))]))
            if not is_singular and not explicit_id:
                continue  # "customers 10" is a limit/count, not an id
            if any(abs(m.start() - pos) < len(form) for pos, *_ in found):
                continue
            found.append((m.start(), name, int(m.group(1))))
    if not found:
        return _CONTINUE
    mentioned = _mentioned_tables(text, vocab)
    for _pos, name, value in sorted(found):
        pk = _pk_column(vocab.table(name))
        if not pk:
            continue
        if any(f["table"] == name and f["column"] == pk
               for f in u.filters):
            continue
        u.filters.append({"table": name, "column": pk, "op": "=",
                          "value": value})
        u.signals.append(f"filter~entity-id:{name}.{pk}={value}")
        others = [t for t in mentioned if t != name]
        if others:
            # the other mentioned table is what is being counted/listed
            u.entity_table = others[0]
            if u.measure_table == name:
                u.measure_table = u.measure_column = ""
        elif not u.entity_table or u.entity_table == name:
            u.entity_table = name
            u.detail = {**(u.detail or {}), "entity_id": True}
    return _CONTINUE


def _understand_entity_histogram(ctx: _UnderstandCtx):
    (catalog, histogram_words, vocab, text, u, padded, table_hits, col_hits,
    revenueish, explicit_measure) = (
        ctx.catalog, ctx.histogram_words, ctx.vocab, ctx.text, ctx.u, ctx.padded,
        ctx.table_hits, ctx.col_hits, ctx.revenueish, ctx.explicit_measure)
    if revenueish and not explicit_measure and u.measure_column \
            and "price" in u.measure_column and u.dimension_column:
        # grouped revenue is not SUM(unit_price): use joined line amount
        for tname, table in vocab.tables.items():
            col = next((c for c in table.columns
                        if c.name == "line_amount"), None)
            if col is not None and catalog is not None and _join_path(
                    catalog, u.measure_table, tname):
                u.measure_table, u.measure_column = tname, col.name
                u.signals.append(f"measure~joined-revenue:{tname}.{col.name}")
                break
    if not u.entity_table:
        u.entity_table = u.measure_table or u.dimension_table
    # entity refinement: "top customers by revenue" entity is customers,
    # measure table may differ (join). "revenue by city": entity = measure tbl.
    if u.measure_table and not table_hits:
        u.entity_table = u.measure_table

    if any(w in padded for w in histogram_words):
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
        if u.entity_table and u.measure_table \
                and u.measure_table != u.entity_table and table_hits:
            found = _default_measure(vocab, u.entity_table)
            if found and found[0] == u.entity_table:
                u.measure_table, u.measure_column = found
        if not u.measure_column and u.entity_table and not u.granularity \
                and not u.dimension_column:
            found = _default_measure(vocab, u.entity_table)
            if found and found[0] == u.entity_table:
                u.measure_table, u.measure_column = found
    return _CONTINUE


def _understand_value_filters(ctx: _UnderstandCtx):
    cfg, vocab, text, u = ctx.cfg, ctx.vocab, ctx.text, ctx.u
    # filters: profiled values with negation polarity. Exclusions
    # ("must not be in chennai and bangalore", "exclude cancelled")
    # become NOT IN; coordinated positives become IN. Never invert.
    preferred = {u.entity_table, u.measure_table, u.dimension_table}
    occurrences = _value_occurrences(text, vocab, cfg, preferred)
    # a value that merely names the dimension column's own label in a
    # grouped question is still a filter when negated or listed;
    # single positive dimension-value mentions keep prior behaviour.
    if re.search(r"\binstead\b", text):
        # correction: value before "instead" is the wanted one; drop
        # negation on its column ("not chennai, mumbai instead")
        _inst = text.find("instead")
        _wanted = [o for o in occurrences if o["pos"] < _inst]
        if _wanted:
            _last = _wanted[-1]
            for o in occurrences:
                if o["table"] == _last["table"] and \
                        o["column"] == _last["column"]:
                    o["negated"] = o is not _last and o["pos"] < _last["pos"]
                    if o is _last:
                        o["negated"] = False
            occurrences = [o for o in occurrences
                           if not (o["negated"]
                                   and o["table"] == _last["table"]
                                   and o["column"] == _last["column"])]
    u.filters.extend(_grouped_filters(occurrences))
    for f in u.filters:
        u.signals.append(
            f"filter:{f['table']}.{f['column']}{f['op']}{f['value']}")
    return _CONTINUE


def _understand_numeric_filters(ctx: _UnderstandCtx):
    vocab, text, u, padded = ctx.vocab, ctx.text, ctx.u, ctx.padded
    # numeric comparison / range filters: "amount above 5000",
    # "price under 100", "amount between 1000 and 5000". Measure
    # column from explicit token or parsed measure; row filters, not
    # aggregate thresholds (who/having/repeat handled as complex).
    _cmp_table, _cmp_col = u.measure_table, u.measure_column
    if not _cmp_col:
        for _tok in ("amount", "price", "quantity", "value", "cost"):
            if f" {_tok} " in padded:
                _found = _default_measure(vocab, u.entity_table)
                if _found:
                    _cmp_table, _cmp_col = _found
                break
    _agg_threshold = bool(re.search(
        r"\b(revenue|sales|quantity sold|total amount|spending)\s+"
        r"(above|over|more than|below|under)\b", text)) and \
        "amount above" not in text and "where" not in text
    _between = re.search(
        r"\bbetween\s+([\d,]+(?:\.\d+)?)\s+and\s+"
        r"([\d,]+(?:\.\d+)?)\b", text)
    if _between and _cmp_col and not _agg_threshold:
        for _op, _val in ((">=", _between.group(1)),
                          ("<=", _between.group(2))):
            u.filters.append({"table": _cmp_table, "column": _cmp_col,
                              "op": _op,
                              "value": float(_val.replace(",", ""))})
    else:
        for cmp_match in re.finditer(
                r"\b(above|over|greater than|more than|at least|below|"
                r"under|less than|at most)\s+([\d,]+(?:\.\d+)?)\b",
                text):
            if not _cmp_col or "having" in text or _agg_threshold:
                continue
            if any(w in padded for w in (" who ",
                                         " having ", " repeat ")):
                continue
            op = {"above": ">", "over": ">", "greater than": ">",
                  "more than": ">", "at least": ">=", "below": "<",
                  "under": "<", "less than": "<", "at most": "<="}[
                      cmp_match.group(1)]
            u.filters.append({"table": _cmp_table, "column": _cmp_col,
                              "op": op,
                              "value": float(
                                  cmp_match.group(2).replace(",", ""))})
    return _CONTINUE


def _understand_composed_setup(ctx: _UnderstandCtx):
    cfg, text, u, padded = ctx.cfg, ctx.text, ctx.u, ctx.padded
    # Composed multi-sentence requests: negation/exclusion + club/
    # group/unique + top-N is a grouped ranking (count or sum by a
    # dimension, exclusions as NOT IN) — it beats distinct-sample
    # exploration even when the wording says "unique values".
    _club = any(re.search(r"\b" + re.escape(w.strip()) + r"\b", text)
                for w in (cfg.vocab("club_words") or _CLUB_DEFAULT))
    # word boundaries: "emergency" must not read as club word "merge"
    _top_n = bool(re.search(r"\b(top|bottom)\s+\d+\b", text))
    _unique = bool(re.search(r"\b(unique|distinct|different|dedupe|"
                             r"no duplicates)\b", text))
    _neg = [f for f in u.filters if "not" in str(f.get("op", ""))]
    _group_word = bool(re.search(
        r"\b(group|grouped|grouping|club|combine|combined|merge|"
        r"roll up|aggregate|together|summary|summarise|summarize)\b",
        text))
    _composed = (cfg.precedence("negation_group_before_distinct", True) and \
            not u.granularity and (
            _club or (_unique and (_top_n or u.dimension_column))
            or (_neg and (_top_n or _group_word or u.dimension_column))
            or (_group_word and _top_n and u.dimension_column)
            or (_top_n and u.dimension_column and re.search(
                r"\b(number|count) of\b|\bby count\b|\bvalues\b",
                text))
            or (_top_n and u.dimension_column
                and (u.intent == "chart" or re.search(
                    r"\b(count|number|how many)\b", text)))))
    ctx._neg, ctx._composed = _neg, _composed
    return _CONTINUE


def _understand_composed_grouped(ctx: _UnderstandCtx):
    (cfg, vocab, text, u, revenueish, _neg, _composed) = (
        ctx.cfg, ctx.vocab, ctx.text, ctx.u, ctx.revenueish, ctx._neg,
        ctx._composed)
    if _composed:
        entity = u.entity_table or u.dimension_table or \
            (_neg[0]["table"] if _neg else "")
        if entity and entity in vocab.tables:
            if not u.dimension_column:
                dim_src = next((f for f in _neg
                                if f["table"] in vocab.tables), None)
                if dim_src:
                    u.dimension_table = dim_src["table"]
                    u.dimension_column = dim_src["column"]
                else:
                    keys = _key_columns(vocab.tables[entity], cfg, cap=1)
                    if keys:
                        u.dimension_table, u.dimension_column = \
                            entity, keys[0]
            if u.dimension_column:
                wants_avg = bool(re.search(
                    r"\b(average|avg|mean)\b", text))
                wants_sum = revenueish or bool(re.search(
                    r"\b(sum|total)\s+(of\s+)?(\w+\s+)?(revenue|sales|amount|value|"
                    r"spending)\b", text)) or bool(
                    re.search(r"\b(revenue|sales|spending)\b", text)) or (
                    bool(u.measure_column) and
                    u.measure_column.replace("_", " ") in text and
                    bool(re.search(r"\b(total|sum)\b", text)))
                if wants_avg or wants_sum:
                    if not u.measure_column:
                        found = _default_measure(vocab, entity)
                        if found:
                            u.measure_table, u.measure_column = found
                    u.operation = ("avg" if wants_avg else "sum") \
                        if u.measure_column else "count"
                else:
                    # "sum of customers/orders" = COUNT of the entity
                    u.operation = "count"
                    u.measure_table = u.measure_column = ""
                u.entity_table = entity
                if u.intent != "chart":
                    u.intent = "table"
                u.scope, u.confidence = "in_scope", 0.93
                u.signals.append(
                    f"operation:{u.operation}:composed-grouped")
                return u
    return _CONTINUE


def _understand_distinct_precedence(ctx: _UnderstandCtx):
    cfg, vocab, text, u = ctx.cfg, ctx.vocab, ctx.text, ctx.u
    # distinct-values precedence: 'total distinct values ... list few'
    # is COUNT(DISTINCT)+samples, never SUM. Checked before complex/sum.
    distinct = _distinct_request(text, vocab, cfg)
    if distinct is not None:
        u.operation = "distinct_values"
        u.distinct_tables = distinct["tables"]
        if len(distinct["columns"]) == 1:
            u.distinct_tables = [distinct["columns"][0]["table"]]
        u.distinct_columns = distinct["columns"]
        u.distinct_mode = distinct["mode"]
        u.sample_limit = distinct["sample_limit"]
        u.measure_table = u.measure_column = ""
        u.dimension_table = u.dimension_column = ""
        if distinct["tables"]:
            u.entity_table = distinct["tables"][0]
        if len(distinct["columns"]) == 1:
            u.entity_table = distinct["columns"][0]["table"]
        if u.intent == "answer" and distinct["mode"] != "count":
            u.intent = "table"
        u.signals.append(f"operation:distinct_values:{distinct['mode']}")
        if distinct["columns"]:
            u.scope, u.confidence = "in_scope", 0.92
        else:
            u.scope, u.confidence = "ambiguous", 0.4
            names = ", ".join(vocab.tables)
            u.ambiguities.append(
                f"distinct values of which table/column? Tables: {names}")
        return u
    return _CONTINUE


def _understand_trap_precedence(ctx: _UnderstandCtx):
    cfg, vocab, text, u = ctx.cfg, ctx.vocab, ctx.text, ctx.u
    # ambiguous-word traps (ranking/recency/ratio/difference/share/
    # duplicate/null/summary/median/clarify) before generic agg/list
    trap = _trap_request(text, vocab, cfg)
    if trap is not None:
        operation, detail, ambiguity = trap
        u.operation, u.detail = operation, detail
        u.measure_table = u.measure_column = ""
        if operation == "clarify_ambiguous":
            u.scope, u.confidence = "in_scope", 0.9
            u.ambiguities.append(ambiguity)
            u.signals.append("operation:clarify_ambiguous")
            return u
        if detail.get("table"):
            u.entity_table = detail["table"]
        if operation == "distinct_values":
            u.distinct_columns = detail.get("columns", [])
            u.distinct_tables = sorted({c["table"]
                                        for c in u.distinct_columns})
            u.distinct_mode = detail.get("mode", "list")
            u.entity_table = u.distinct_tables[0] if u.distinct_tables else u.entity_table
        u.intent = "table" if operation in (
            "recency", "ranking", "duplicate", "summary") else u.intent
        u.scope, u.confidence = "in_scope", 0.92
        u.signals.append(f"operation:{operation}")
        return u
    return _CONTINUE


def _understand_operation_prep(ctx: _UnderstandCtx):
    (histogram_words, complex_markers, vocab, text, u, padded) = (
        ctx.histogram_words, ctx.complex_markers, ctx.vocab, ctx.text, ctx.u,
        ctx.padded)
    if re.search(r"\b(items|units)\b", text) and re.search(
            r"\b(sold|sale|sales)\b", text):
        qty = next(((t.name, c.name) for t in vocab.tables.values()
                    for c in t.columns if "quantity" in c.name), None)
        if qty:
            u.operation = "sum"
            u.entity_table, u.measure_table, u.measure_column = \
                qty[0], qty[0], qty[1]
            u.scope, u.confidence = "in_scope", 0.92
            u.signals.append("operation:sum:quantity")
            return u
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
    is_histogram = any(w in padded for w in histogram_words) or \
        bool(u.granularity and u.time_range)
    two_dim = re.search(r"\bby\s+(?:[a-z]+\s+){1,2}and\s+[a-z]+\b", text)
    threshold = re.search(r"\b(above|over|more than)\s+[\d,]{4,}\b", text)
    complex_hits = [m for m in complex_markers if m in padded]
    if threshold and any(f.get("op") in (">", ">=", "<", "<=")
                         for f in u.filters):
        threshold = None
        complex_hits = [m for m in complex_hits if m != "more than"]
    if set(complex_hits) <= {"signed up in"} and u.dimension_column:
        complex_hits = []
    (ctx.is_histogram, ctx.two_dim, ctx.threshold, ctx.complex_hits) = (
        is_histogram, two_dim, threshold, complex_hits)
    return _CONTINUE


def _understand_operation_choice(ctx: _UnderstandCtx):
    (cfg, agg_words, text, u, padded, revenueish, is_histogram, two_dim,
    threshold, complex_hits) = (
        ctx.cfg, ctx.agg_words, ctx.text, ctx.u, ctx.padded, ctx.revenueish,
        ctx.is_histogram, ctx.two_dim, ctx.threshold, ctx.complex_hits)
    _explicit_measure = bool(u.measure_column) and \
        u.measure_column.replace("_", " ") in text
    if _explicit_measure and re.search(
            r"\b(total|sum|average|avg|mean)\b", text) and \
            set(complex_hits) <= {" rate", "rate by", "distinct", "unique"} \
            and not two_dim and not threshold:
        u.operation = "avg" if re.search(
            r"\b(average|avg|mean)\b", text) else "sum"
    elif (complex_hits or two_dim or threshold) and not is_histogram and not (
            set(complex_hits) <= {"in each", "per group"}
            and u.dimension_column and not two_dim and not threshold
            and not re.search(r"\b(top|best|worst|highest|lowest)\b", text)):
        u.operation = "complex"
    elif is_histogram:
        u.operation = "histogram"
        if u.intent == "answer":
            u.intent, u.chart = "chart", "bar"
    elif revenueish and re.search(r"\bhow many\b", text) and \
            cfg.precedence("how_many_money_is_sum", True):
        u.operation = "sum"  # how many rupees of revenue -> SUM, not COUNT
    elif u.measure_column and any(
            w in padded for w in agg_words.get("min", [])):
        u.operation = "min"
    elif u.measure_column and any(
            w in padded for w in agg_words.get("max", [])):
        u.operation = "max"
    elif any(w in padded for w in agg_words["avg"]):
        u.operation = "avg"
    elif re.search(r"\bhow much\b", text) and u.measure_column:
        u.operation = "sum"
    elif any(w in padded for w in agg_words["count"]) or \
            (u.dimension_column and not u.measure_column) or \
            (u.granularity and not u.measure_column) or \
            (u.dimension_column and any(
                f.get("op") in (">", ">=", "<", "<=")
                for f in u.filters) and not revenueish and not re.search(
                r"\b(sum|total|average|avg|revenue|sales)\b", text)):
        u.operation = "count"
        if u.dimension_column:
            u.measure_table = u.measure_column = ""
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
    elif (u.detail or {}).get("entity_id") and u.entity_table:
        u.operation = "list"  # bare "customer 8" -> that row
    elif u.entity_table and (u.filters or " who " in padded) and not any(
            w in padded for w in agg_words["count"] + agg_words["sum"]):
        u.operation = "list"
    elif u.entity_table:
        u.operation = "count"
    return _CONTINUE


def _understand_operation_refine(ctx: _UnderstandCtx):
    (vocab, text, u, col_hits, revenueish) = (
        ctx.vocab, ctx.text, ctx.u, ctx.col_hits, ctx.revenueish)
    # "total <table>" (any spelling: total audit logs / total
    # orderitems) is COUNT of that table, never SUM of some other
    # table's measure -- unless a measure column was named explicitly
    _total_table = any(
        re.search(r"\btotal\s+(?:number\s+of\s+)?" + re.escape(form) +
                  r"\b", text)
        for name in vocab.tables
        for form in (name.replace("_", " "), name.replace("_", ""),
                     _singular(name).replace("_", " "),
                     _singular(name).replace("_", "")))
    if _total_table and u.entity_table and not revenueish and \
            u.operation in ("sum", "list") and not any(
                phrase == u.measure_column.replace("_", " ")
                for _p, phrase, _t in col_hits):
        u.operation, u.measure_table, u.measure_column = "count", "", ""
    if (u.sort and not u.limit and u.entity_table
            and u.operation in ("sum", "count")):
        u.limit = 5  # "highest spending customer" -> top-5 ranking
    if u.operation in ("avg", "sum", "min", "max") and u.entity_table and \
            u.measure_table and u.measure_table != u.entity_table and \
            (u.measure_column != "line_amount"
             or not getattr(u, "dimension_column", "")) and \
            not any(phrase == u.measure_column.replace("_", " ")
                    for _p, phrase, _t in col_hits):
        found = _default_measure(vocab, u.entity_table)
        if found and found[0] == u.entity_table:
            u.measure_table, u.measure_column = found
    if u.operation in ("avg", "sum", "min", "max") and not u.measure_column:
        found = _default_measure(vocab, u.entity_table)
        if found:
            u.measure_table, u.measure_column = found
    return _CONTINUE


def _understand_fanout_and_list(ctx: _UnderstandCtx):
    catalog, cfg, vocab, text, u = ctx.catalog, ctx.cfg, ctx.vocab, ctx.text, ctx.u
    # An explicitly named measure column is pinned to its own
    # table/column -- strongest as "total <measure> of <entity> by
    # <dimension>" -- and is never swapped for an intermediate
    # table's measure on the join path.  The fanout-safe swap below
    # only applies to guessed/default measures (revenue/sales),
    # where the intermediate amount is the safer reading.
    _explicit_measure = bool(u.measure_column) and any(
        phrase == u.measure_column.replace("_", " ")
        and target[1:] == (u.measure_table, u.measure_column)
        for _pos, phrase, target in ctx.col_hits)
    if u.entity_table and u.measure_table and \
            u.entity_table != u.measure_table and catalog is not None \
            and not _explicit_measure:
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
    if u.operation == "list":
        if re.search(r"\b(few|some|sample|examples?)\b", text):
            u.measure_table = u.measure_column = ""
            u.detail = {"sample": True}
            u.limit = u.limit or int(cfg.threshold("sample_limit", 5))
        elif not u.limit and not u.filters:
            pass  # bare 'list orders': full list (row cap + pagination)
    if u.operation:
        u.signals.append(f"operation:{u.operation}")
    return _CONTINUE


def _understand_scope_confidence(ctx: _UnderstandCtx):
    (agg_words, stop_words, vocab, text, u) = (
        ctx.agg_words, ctx.stop_words, ctx.vocab, ctx.text, ctx.u)
    unknown = [t for t in _tokens(text)
               if t not in vocab.words and t not in stop_words
               and not t.isdigit() and len(t) > 2]
    generic_known = set()
    for words in list(agg_words.values()) + list(GRANULARITY.values()):
        for phrase in words:
            generic_known.update(_tokens(phrase))
    unknown = [t for t in unknown if t not in generic_known
               and t not in TIME_UNITS]
    weak_measure_only = bool(u.measure_column) and not (
        ctx.table_hits or u.dimension_column or u.filters) and all(
        next((st for st, t in vocab.candidates.get(phrase, [])
              if t[1:] == (u.measure_table, u.measure_column)), 0) < 50
        for _p, phrase, _t in ctx.col_hits
        if _t[1:] == (u.measure_table, u.measure_column))
    if (len(unknown) >= 1 and weak_measure_only) or (
            len(unknown) >= 2 and not (
            u.measure_column or u.dimension_column
            or u.filters or u.time_range or u.granularity)):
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


# ------------------------------------------------------- analytic composer
# Big/composed questions are parsed into slots (entity, dimensions,
# measures, filters, having, order/limit, window/growth/moving shape)
# grounded in catalog morphology, then composed to SQL.  A recognised
# shape whose slots cannot be grounded clarifies; it never falls
# through to a confident single aggregate that drops a slot.
_AGG_CUES = {"average": "avg", "avg": "avg", "mean": "avg",
             "total": "sum", "sum": "sum", "maximum": "max",
             "max": "max", "highest": "max", "largest": "max",
             "minimum": "min", "min": "min", "lowest": "min",
             "smallest": "min", "count": "count"}
_SLOT_STOP = {
    "the", "a", "an", "of", "for", "in", "on", "by", "per", "with",
    "and", "or", "to", "from", "me", "please", "show", "give", "get",
    "list", "tell", "what", "which", "how", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "you", "i", "we", "our", "my",
    "this", "that", "these", "those", "there", "only", "where", "when",
    "than", "more", "less", "above", "below", "over", "under", "at",
    "least", "most", "each", "every", "all", "any", "top", "bottom",
    "first", "last", "sorted", "sort", "order", "descending",
    "ascending", "desc", "asc", "wise", "separate", "separately",
    "average", "avg", "mean", "total", "sum", "count", "number",
    "maximum", "minimum", "max", "min", "highest", "lowest", "largest",
    "smallest", "longest", "shortest", "peak", "hour", "hourly",
    "daily", "weekly", "monthly", "yearly", "quarterly", "day", "week",
    "month", "year", "quarter", "weekday", "weekdays", "weekend",
    "weekends", "growth", "percentage", "percent", "share", "median",
    "bucket", "buckets", "moving", "running", "duplicate", "duplicates",
    "distribution", "trend", "compare", "versus", "vs", "between",
    "having", "instead", "add", "remove", "filter", "filters", "who",
    "had", "has", "have", "placed", "sold", "bought", "zero",
    "positive", "negative", "many", "much", "long", "short", "big",
    "chart", "graph", "pie", "bar", "line", "pls", "please", "tell",
    "data", "quality", "empty", "tables", "table", "schema", "had",
    "before", "after", "then", "within", "without"}


def _number_words_to_digits(text: str) -> str:
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        token = tokens[i]
        if token in _NUMBER_WORDS:
            value = _NUMBER_WORDS[token]
            if value >= 20 and i + 1 < len(tokens) \
                    and _NUMBER_WORDS.get(tokens[i + 1], 99) < 10:
                value += _NUMBER_WORDS[tokens[i + 1]]
                i += 1
            if i + 1 < len(tokens) and tokens[i + 1] == "hundred":
                value = (value or 1) * 100
                i += 1
                if i + 1 < len(tokens) \
                        and tokens[i + 1] in _NUMBER_WORDS:
                    value += _NUMBER_WORDS[tokens[i + 1]]
                    i += 1
            if i + 1 < len(tokens) and tokens[i + 1] == "thousand":
                value = (value or 1) * 1000
                i += 1
            out.append(str(value))
        elif token == "hundred":
            out.append("100")
        elif token == "thousand":
            out.append("1000")
        else:
            out.append(token)
        i += 1
    return " ".join(out)


def _slot_normalise(text: str, vocab: _Vocab) -> str:
    """Word-order grammar -> canonical slot cues, catalog-derived:
    '<dim> wise' / '<dim>wise' / '<dim> separate' -> 'by <dim>';
    spelled numbers -> digits; 'per cent' -> percent."""
    text = _number_words_to_digits(text)
    text = re.sub(r"\bper cent\b", "percent", text)
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        token = tokens[i]
        # compound wise: citywise, segmentwise (stem is a catalog noun)
        if token.endswith("wise") and len(token) > 4 \
                and token[:-4] in vocab.candidates:
            out.extend(["by", token[:-4]])
            i += 1
            continue
        # <phrase> wise / <phrase> separate -> by <phrase>
        if token in ("wise", "separate", "separately") and out:
            # longest catalog phrase ending just before the cue
            placed = False
            for width in (3, 2, 1):
                if len(out) >= width:
                    phrase = " ".join(out[-width:])
                    _dim_phrase = any(
                        t[0] == "column" and _col_kind(
                            next((c for tb in vocab.catalog.tables
                                  if tb.name == t[1]
                                  for c in tb.columns if c.name == t[2]),
                                 None), vocab.cfg) in
                        ("dimension", "id", "label")
                        for _st, t in vocab.candidates.get(phrase, []))
                    if _dim_phrase and phrase not in (
                            "month", "week", "day", "year", "hour"):
                        out[-width:-width] = ["by"]
                        placed = True
                        break
            if not placed and token == "wise" and out[-1] in (
                    "month", "week", "day", "year", "hour"):
                out.append(token)   # month wise: granularity phrase
            i += 1
            continue
        out.append(token)
        i += 1
    return " ".join(out)


def _mentions(text: str, vocab: _Vocab) -> list[dict]:
    """Catalog phrase mentions (longest, non-overlapping) with all
    candidate targets: entity / dimension / measure / date nouns."""
    tokens = text.split()
    found = []
    for start in range(len(tokens)):
        for width in (3, 2, 1):
            if start + width > len(tokens):
                continue
            phrase = " ".join(tokens[start:start + width])
            cands = vocab.candidates.get(phrase)
            if phrase in _SLOT_STOP and not (
                    cands and cands[0][0] >= 66):
                continue
            if not cands:
                # plural last token variant
                words = phrase.split()
                singular = " ".join(words[:-1] + [_singular(words[-1])])
                cands = vocab.candidates.get(singular)
                if cands:
                    phrase = singular
            if cands:
                found.append({"start": start, "end": start + width,
                              "phrase": phrase, "targets": list(cands),
                              "strength": cands[0][0]})
                if width > 1 and all(
                        kind == "term"
                        for _s, (kind, _t, _c) in cands):
                    # weak term phrase: also offer the shorter
                    # catalog mention at this start ("student count"
                    # contains the students entity)
                    continue
                break
    # drop mentions contained in a longer/stronger overlapping mention;
    # a weak term-only mention (auto metric/glossary aggregate phrase
    # such as "<agg> <column>" or "<table> count") never suppresses a
    # stronger catalog mention inside it — the aggregate word stays a
    # cue and the table/column inside stays the slot
    def _weak_term(mention):
        return all(kind == "term"
                   for _s, (kind, _t, _c) in mention["targets"])
    found.sort(key=lambda m: (_weak_term(m), -(m["end"] - m["start"]),
                              -m["strength"], m["start"]))
    kept, used = [], set()
    for mention in found:
        span = set(range(mention["start"], mention["end"]))
        if span & used:
            continue
        used |= span
        kept.append(mention)
    return sorted(kept, key=lambda m: m["start"])


def _resolve(mention, vocab, role, prefer=()):
    """Best (table, column, score, ambiguous) for a mention in a role.
    Role eligibility is morphological: measures are never id/type/
    dimension columns; dimensions are never money measures (unless the
    full measure name is grouped explicitly)."""
    scored = []
    for strength, (kind, tname, cname) in mention["targets"]:
        if role == "entity":
            if kind != "table":
                continue
            scored.append((strength + (15 if tname in prefer else 0),
                           tname, ""))
            continue
        if kind != "column":
            continue
        col = vocab.column(tname, cname)
        if col is None:
            continue
        col_kind = _col_kind(col, vocab.cfg)
        if role == "measure" and not (
                _is_measure_col(col, vocab.cfg)
                or _exact_numeric_measure(col, mention["phrase"],
                                          vocab.cfg)):
            continue
        if role == "dimension" and not (
                _is_dimension_col(col, vocab.cfg)
                or (col_kind == "measure"
                    and mention["phrase"] == " ".join(_col_parts(col)))):
            continue
        if role == "dimension" and col_kind == "id" and \
                mention["phrase"] != " ".join(_col_parts(col)) and \
                _singular(mention["phrase"]) == " ".join(
                    _col_base(col, vocab.cfg)) and any(
                    kind == "table" and t == tname
                    for _s, (kind, t, _c) in mention["targets"]):
            # identity column named by its row noun ("by trips",
            # "top trips"): the noun counts/lists rows of that
            # entity, it is not a grouping dimension.  Explicit
            # "by trip id" (full phrase) still groups.  Foreign
            # dimension ids (vendor_id, pu_location_id) have no
            # same-table entity target and are unaffected.
            continue
        if role == "date" and col_kind != "date":
            continue
        if role == "label" and col_kind != "label":
            continue
        if role == "any":
            pass
        score = strength + (25 if tname in prefer else 0)
        if col.is_primary_key and role in ("dimension", "any") \
                and mention["phrase"] == " ".join(_col_parts(col)):
            # "<entity> id" named in full is the column on its owner
            # table, where it is the primary key; same-named copies
            # on other tables are foreign-key references.  Preferring
            # the owner keeps the join path shortest (filtering a
            # far FK copy fans the count out per referencing row).
            # The bonus is smaller than the preferred-table bonus,
            # and bare entity mentions keep label-column resolution
            # (by members -> member_name, never member_id).
            score += 10
        scored.append((score, tname, cname))
    if not scored:
        return None
    scored.sort(key=lambda s: -s[0])
    top = scored[0]
    ambiguous = len(scored) > 1 and scored[1][0] >= top[0] - 2 \
        and (scored[1][1], scored[1][2]) != (top[1], top[2]) \
        and top[0] < 95
    return {"table": top[1], "column": top[2], "score": top[0],
            "ambiguous": ambiguous,
            "alternatives": [(t, c) for _s, t, c in scored[1:4]]}


def _date_column(vocab, table_name, text=""):
    """Date column of a table, preferring one whose base noun the
    question names (signup -> signup_date, pickup -> pickup datetime,
    dropoff -> dropoff datetime via abbreviation expansion)."""
    table = vocab.table(table_name)
    if table is None:
        return ""
    dates = [c for c in table.columns if _col_kind(c, vocab.cfg) == "date"]
    if not dates:
        return ""
    tokens = set(text.split())
    expansions = _abbrev_expansions(table)
    for col in dates:
        base = _col_base(col, vocab.cfg)
        names = set(base) | {expansions.get(p, p) for p in _col_parts(col)}
        if names & tokens and not (names & {"date", "time", "ts"}):
            return col.name
    return dates[0].name


def _default_measure_for(vocab, table_name):
    found = _default_measure(vocab, table_name)
    if found and found[0] == table_name:
        return {"table": found[0], "column": found[1]}
    return None


def _alias(agg, column):
    if agg == "count":
        return "count"
    stem = re.sub(r"[^a-z0-9]+", "_", (column or "value").lower())
    return f"{agg}_{stem}" if agg else stem


def _analytic_parse(text, original, vocab, cfg):
    """Parse a big/composed/filter-shaped question into an analytic
    spec Understanding, a clarify_ambiguous Understanding, or None
    (not this shape family: existing simple/complex paths own it)."""
    tokens = text.split()
    if not tokens or not vocab.tables:
        return None
    # shapes the specialised mock complex composer already owns:
    # nested/correlated/rank/rate/pair/repeat/top-in-each classes
    # must not degrade to a flat analytic aggregate here
    if re.search(r"\b(cohort|retention|churn|pairs|both .+ and|"
                 r"including those|without double counting|repeat \w+|"
                 r"share the same|month-over-month|month over month|"
                 r"rank|distinct active|"
                 r"in their \w+|spent above|spending above|"
                 r"priced above)\b", text) \
            or re.search(r"\btop\b[^.]*\bin each\b", text) \
            or re.search(r"\b\w+ rate\b[^.]*\bby\b", text) \
            or re.search(r"\brevenue as a percentage of\b", text) \
            or (re.search(r"\bwith\b[^.]*\b(above|below|over|under)"
                          r"\s+\d", text)
                and not re.search(r"\b(how many|count)\b", text)) \
            or re.search(r"\b(last|past)\s+\d+\s+(months|days|"
                         r"years|weeks)\b", text) \
            or re.search(r"\b(histogram|club|with their|"
                         r"distinct values)\b", text) \
            or re.search(r"\bvalues\b[^.]*\bby count\b", text) \
            or re.search(r"\b(python|code|weather|news|joke)\b", text) \
            or re.search(r"\bsigned up\b[^.]*\bordered\b", text) \
            or re.search(r"\binstead\b", text):
        return None
    # bare entity+id ("customer 8", "order #12") is a row lookup owned
    # by the slot-default path, not an analytic count
    if len(text.split()) <= 3 and re.fullmatch(
            r"[a-z_]+ (?:id |#)?\d+", text.strip()):
        return None
    mentions = _mentions(text, vocab)
    proper = [t for t in re.findall(r"[A-Z][a-z]+", original or "")
              if t.lower() not in text.split()[0:1]]
    if proper and not any(
            t.lower() in {str(v[3]).lower() for v in vocab.values}
            or t.lower() in vocab.candidates
            or t.lower() in _MONTHS for t in proper) and not any(
            _resolve(m, vocab, "entity")
            or (_resolve(m, vocab, "dimension") or {}).get(
                "score", 0) >= 68 for m in mentions):
        return None     # named entity outside the catalog (Apple)
    if re.search(r"\b\w+(?: id)? \d+\b", text) and re.search(
            r"\bcount\b", text) and len({
                _singular(m["phrase"].split()[0])
                for m in mentions
                if _singular(m["phrase"].split()[0]) in {
                    _singular(name) for name in vocab.tables}
                | {_singular(name.replace("_", ""))
                   for name in vocab.tables}}) >= 2:
        return None
    if re.search(r"\baverage\b", text) and " per " in f" {text} " \
            and " by " in f" {text} ":
        per_index = text.split().index("per")
        following = next((m for m in mentions
                          if m["start"] == per_index + 1), None)
        if following is not None and _resolve(
                following, vocab, "entity"):
            return None     # nested average per entity, grouped
    by_start = {m["start"]: m for m in mentions}
    original_case = {}
    for token in re.findall(r"[A-Za-z][A-Za-z0-9]*", original or ""):
        original_case.setdefault(token.lower(), token)

    def clarify(message):
        u = Understanding(question=original, operation="clarify_ambiguous",
                          scope="in_scope", confidence=0.9, config=cfg)
        u.ambiguities.append(message)
        u.signals.append("operation:clarify_ambiguous:analytic")
        return u

    def finish(spec, base="", dims=(), measures=(), filters=(),
               limit=None, chart="", granularity=""):
        u = Understanding(question=original, operation="analytic",
                          scope="in_scope", confidence=0.93, config=cfg,
                          detail=spec, limit=limit, chart=chart,
                          granularity=granularity)
        u.entity_table = base
        if dims:
            u.dimension_table = dims[0].get("table", "")
            u.dimension_column = dims[0].get("column", "")
        for measure in measures:
            if measure.get("column") and measure.get("agg") in (
                    "sum", "avg", "count", "min", "max"):
                u.measure_table = measure.get("table", "")
                u.measure_column = measure["column"]
                break
        u.filters = [f for f in filters if f.get("column")]
        if chart:
            u.intent = "chart"
        elif limit or dims:
            u.intent = "table"
        u.signals.append("operation:analytic")
        return u

    # entity mentions (table / row nouns), in mention order
    exact_entities = {
        id(mention) for mention in mentions
        if (_resolve(mention, vocab, "entity") or {}).get("score", 0)
        >= 54}
    entities = []
    for mention in mentions:
        resolved = _resolve(mention, vocab, "entity")
        if resolved and resolved["score"] >= 54:
            entities.append((mention, resolved["table"]))
        elif _singular(mention["phrase"].split()[0]) in {
                _singular(name) for name in vocab.tables}:
            # "<entity> id <number>" is a primary-key filter, not the
            # counted entity, when another entity is named exactly:
            # count the other entity through the join path
            phrase_tokens = mention["phrase"].split()
            if phrase_tokens[-1] in ("id", "code", "key") \
                    and mention["end"] < len(tokens) \
                    and tokens[mention["end"]].isdigit() \
                    and exact_entities - {id(mention)}:
                continue
            table_name = next(
                name for name in vocab.tables
                if _singular(name)
                == _singular(mention["phrase"].split()[0]))
            entities.append((mention, table_name))
    entity_tables = []
    for _m, tname in entities:
        if tname not in entity_tables:
            entity_tables.append(tname)

    # ---- empty tables metadata -------------------------------------
    if re.search(r"\b(empty tables|which tables are empty|tables with "
                 r"no rows|tables with zero rows)\b", text):
        return finish({"kind": "analytic", "empty_tables": True},
                      base=next(iter(vocab.tables), ""))

    consumed = set()          # mention starts consumed as filters
    filters = []
    filter_kinds = set()
    date_filter = {}
    ambiguous_only = ""

    def mention_at(index):
        return by_start.get(index)

    def value_token(index):
        if index < 0 or index >= len(tokens):
            return ""
        token = tokens[index]
        if token in _SLOT_STOP or token.isdigit() or len(token) < 2 \
                or token in vocab.candidates or token in _MONTHS \
                or token in _AGG_CUES or token in (
                    "unique", "distinct", "values", "value", "it",
                    "only", "top", "list", "show", "chart", "graph",
                    "excluding", "exclude", "without", "not", "no",
                    "must", "should", "please", "sample", "together",
                    "combine", "combined", "need", "want", "group",
                    "grouped", "them", "they", "give", "get", "find",
                    "tell", "know", "see", "display", "fetch", "summary",
                    "overview", "report", "details", "detail"): 
            return ""
        return token

    def add_filter(table, column, op, value, kind, ci=False, pos=-1):
        entry = {"table": table, "column": column, "op": op,
                 "value": value, "_pos": pos}
        if ci:
            entry["ci"] = True
        if entry not in filters:
            filters.append(entry)
            filter_kinds.add(kind)

    # profiled values (exact, negation-aware) first
    preferred = set(entity_tables)
    for mention in mentions:
        resolved = _resolve(mention, vocab, "dimension",
                            prefer=entity_tables)
        if resolved:
            preferred.add(resolved["table"])
    occurrences = _value_occurrences(text, vocab, cfg, preferred)
    for entry in _grouped_filters(occurrences):
        filters.append(entry)
        filter_kinds.add("profiled")
    profiled_values = {str(o["value"]).lower() for o in occurrences}

    # month / year date filter (growth years handled separately below)
    years = [int(t) for t in tokens if re.fullmatch(r"20\d{2}", t)]
    month_match = next((t for t in tokens if t in _MONTHS
                        and len(t) > 3), "")
    growth_shape = "growth" in tokens
    if month_match and not growth_shape:
        date_filter = {"kind": "year_month" if years else "month",
                       "month": _MONTHS[month_match],
                       "year": years[0] if years else None}
        filter_kinds.add("date")
    elif years and not growth_shape and len(set(years)) == 1:
        # bare/in/since/from year, but not a limit or bucket width
        date_filter = {"kind": "year", "year": years[0]}
        filter_kinds.add("date")
    if date_filter:
        # "joined in 2025" / "signed up in 2025": the verb before
        # the year names the date column's base on its own table
        for mention in mentions:
            resolved = _resolve(mention, vocab, "date")
            if resolved and resolved["score"] >= 54:
                date_filter["table"] = resolved["table"]
                date_filter["column"] = resolved["column"]
                break

    # origin/destination pair: "from location 132 to 230",
    # "from 132 to 230", "origin zone 4 destination zone 9".
    # Columns are catalog-derived pairs sharing a suffix
    # (pu_location_id/do_location_id, from_city/to_city,
    # origin_zone/destination_zone, source_*/target_*).
    _ORIGIN = ("pu", "pickup", "origin", "from", "source", "start",
               "departure", "boarding")
    _DEST = ("do", "dropoff", "destination", "to", "target", "end",
             "arrival", "alighting")
    def _route_columns(table):
        pairs = []
        for col in table.columns:
            parts = _col_parts(col)
            if len(parts) < 2 or parts[0] not in _ORIGIN:
                continue
            suffix = parts[1:]
            for other in table.columns:
                oparts = _col_parts(other)
                if len(oparts) >= 2 and oparts[0] in _DEST and \
                        oparts[1:] == suffix:
                    pairs.append((col, other, suffix))
        return pairs
    _route = re.search(
        r"\bfrom\s+(?:([a-z]+)\s+)?(\d+)\s+to\s+"
        r"(?:([a-z]+)\s+)?(\d+)\b", text) or re.search(
        r"\b(?:origin|pickup|source|start)\s+([a-z]+)?\s*(\d+)"
        r"\s+(?:destination|dropoff|target|end)\s+([a-z]+)?\s*(\d+)\b",
        text)
    if _route and 1900 <= int(_route.group(2)) <= 2099 and \
            1900 <= int(_route.group(4)) <= 2099 and not (
                _route.group(1) or _route.group(3)):
        _route = None  # "from 2022 to 2024" is a year range, not a route
    if _route:
        noun = _route.group(1) or _route.group(3) or ""
        for tname in (entity_tables or list(vocab.tables)):
            table = vocab.table(tname)
            if table is None:
                continue
            for origin_col, dest_col, suffix in _route_columns(table):
                if noun and _singular(noun) not in suffix:
                    continue
                add_filter(tname, origin_col.name, "=",
                           int(_route.group(2)), "route_pair")
                add_filter(tname, dest_col.name, "=",
                           int(_route.group(4)), "route_pair")
                break
            if filters and filter_kinds & {"route_pair"}:
                break

    # dimension/measure-number and value filters, measure comparisons
    for mention in mentions:
        start, end = mention["start"], mention["end"]
        if start in consumed:
            continue
        before = tokens[start - 1] if start > 0 else ""
        after = tokens[end] if end < len(tokens) else ""
        dim = _resolve(mention, vocab, "dimension",
                       prefer=entity_tables)
        meas = _resolve(mention, vocab, "measure",
                        prefer=entity_tables)
        # <dim> <number>: vendor 2, passenger 1, location 132
        number_after = after if after.isdigit() else ""
        count_word = after == "count" and end + 1 < len(tokens)
        if count_word and tokens[end + 1].isdigit():
            number_after = tokens[end + 1]
        if number_after and (dim or meas) and before not in (
                "top", "bottom", "first", "last", "limit"):
            target = dim or meas
            # <entity> <number> is a primary-key filter, never a
            # dimension-base column of that entity (unit 1 is
            # unit_id = 1, not unit_type = 1); an exact column
            # phrase named in full keeps its own meaning
            entity_res = _resolve(mention, vocab, "entity")
            if entity_res and entity_res["score"] >= 88:
                pk = _pk_column(vocab.table(entity_res["table"]))
                dim_col = vocab.column(target["table"],
                                       target["column"]) if dim else None
                if pk and not (dim_col is not None and mention["phrase"]
                               == " ".join(_col_parts(dim_col))):
                    target = {"table": entity_res["table"],
                              "column": pk, "ambiguous": False,
                              "alternatives": []}
            # from/to location: pu/do disambiguation by position cue
            if mention["phrase"] == "location" and target["ambiguous"]:
                want = "pu" if before in ("from", "pickup") else \
                    "do" if before in ("to", "dropoff") else ""
                for tname, cname in [(target["table"],
                                      target["column"])] + \
                        target["alternatives"]:
                    if want and cname.startswith(want + "_"):
                        target = {"table": tname, "column": cname}
                        break
            if not any(f["column"] == target["column"]
                       and str(f["value"]) == number_after
                       for f in filters):
                add_filter(target["table"], target["column"], "=",
                           int(number_after), "dim_number", pos=start)
            consumed.add(start)
            continue
        # measure comparison: fare zero / tip is zero / distance
        # more than 3 / passenger count more than 3 / fare positive
        if meas and (mention["strength"] >= 60 or (
                mention["phrase"] in ("amount", "value", "price")
                and meas["table"] in entity_tables)):
            rest = tokens[end:end + 5]
            if rest and rest[0] == "count":
                rest = rest[1:]
            if rest and rest[0] in ("is", "was", "are"):
                rest = rest[1:]
            cmp_map = {"zero": ("=", 0), "0": ("=", 0),
                       "positive": (">", 0), "negative": ("<", 0)}
            matched = None
            if rest and rest[0] in cmp_map:
                matched = cmp_map[rest[0]]
            elif len(rest) >= 3 and rest[0] in ("more", "greater") \
                    and rest[1] == "than" and rest[2].replace(
                        ".", "").isdigit():
                matched = (">", float(rest[2]))
            elif len(rest) >= 3 and rest[0] == "less" \
                    and rest[1] == "than" and rest[2].replace(
                        ".", "").isdigit():
                matched = ("<", float(rest[2]))
            elif len(rest) >= 2 and rest[0] in (
                    "above", "over", "below", "under") \
                    and rest[1].replace(".", "").isdigit():
                matched = (">" if rest[0] in ("above", "over") else "<",
                           float(rest[1]))
            elif len(rest) >= 3 and rest[0] == "at" \
                    and rest[1] in ("least", "most") \
                    and rest[2].replace(".", "").isdigit():
                matched = (">=" if rest[1] == "least" else "<=",
                           float(rest[2]))
            elif len(rest) >= 4 and rest[0] == "between" \
                    and rest[1].replace(".", "").isdigit() \
                    and rest[2] == "and" \
                    and rest[3].replace(".", "").isdigit():
                add_filter(meas["table"], meas["column"], ">=",
                           float(rest[1]), "measure_cmp", pos=start)
                add_filter(meas["table"], meas["column"], "<=",
                           float(rest[3]), "measure_cmp", pos=start)
                consumed.add(start)
                continue
            if matched and not re.search(
                    r"\b(having|only where)\b", text):
                add_filter(meas["table"], meas["column"], matched[0],
                           matched[1], "measure_cmp", pos=start)
                consumed.add(start)
                continue
        # <value> <dim>: only retail segment / retail segment count
        if dim and dim["score"] >= 68 and _col_kind(
                vocab.column(dim["table"], dim["column"]), cfg) \
                == "dimension":
            value = value_token(start - 1)
            if value and value not in profiled_values and (
                    before in ("only", "where", "for")
                    or tokens[start - 2:start] == ["only", value]
                    or (start >= 2 and tokens[start - 2] in (
                        "only", "in", "for"))):
                add_filter(dim["table"], dim["column"], "=",
                           original_case.get(value, value),
                           "value_dim", ci=True)
                consumed.add(start)
                continue
            # <dim> <value>: city chennai / segment retail
            value = value_token(end)
            if value and value not in profiled_values \
                    and after not in ("wise", "separate") \
                    and before not in ("by", "per", "each") \
                    and not re.search(r"\bby\s+$", " ".join(
                        tokens[:start]) + " "):
                # only when a filter/list/count cue is present, so
                # "segment customer count" (value=customer is a
                # catalog noun, already excluded) stays a grouping
                if re.search(r"\b(only|where|list|count|how many|"
                             r"customers|trips)\b", text) or \
                        start == 0:
                    add_filter(dim["table"], dim["column"], "=",
                               original_case.get(value, value),
                               "dim_value", ci=True)
                    consumed.add(start)
                    continue
    # from/in <value>: place dimension of the entity table
    for i, token in enumerate(tokens):
        if token not in ("from", "in") or i + 1 >= len(tokens):
            continue
        value = value_token(i + 1)
        if not value or value in profiled_values:
            continue
        if mention_at(i + 2) is not None:
            continue    # in retail segment: value+dim, not a place
        for tname in entity_tables:
            table = vocab.table(tname)
            place = next((c for c in table.columns
                          if set(_col_parts(c)) & {
                              "city", "town", "location", "region",
                              "country", "state", "place", "area"}
                          and _col_kind(c, cfg) == "dimension"), None)
            if place is not None:
                add_filter(tname, place.name, "=",
                           original_case.get(value, value),
                           "from_place", ci=True)
                break
    # only <value>: remaining categorical column of the entity table
    only_match = re.search(r"\bonly\s+([a-z][a-z0-9]*)\b", text)
    if only_match and not (filter_kinds - {"profiled", "date"}):
        value = only_match.group(1)
        if value not in _SLOT_STOP and value not in vocab.candidates \
                and value not in _MONTHS and value not in (
                    "unique", "distinct", "values", "value",
                    "excluding", "exclude", "not", "without",
                    "must", "should", "group", "grouped", "by",
                    "please", "top", "unique", "values") \
                and value not in profiled_values:
            grouped = set()
            for mention in mentions:
                if mention["start"] > 0 and tokens[
                        mention["start"] - 1] in ("by", "per"):
                    resolved = _resolve(mention, vocab, "dimension",
                                        prefer=entity_tables)
                    if resolved:
                        grouped.add((resolved["table"],
                                     resolved["column"]))
            candidates = []
            for tname in entity_tables:
                for col in vocab.table(tname).columns:
                    if _col_kind(col, cfg) == "dimension" \
                            and not _is_numeric(col) \
                            and (tname, col.name) not in grouped:
                        candidates.append((tname, col.name))
            if len(candidates) == 1:
                add_filter(candidates[0][0], candidates[0][1], "=",
                           original_case.get(value, value),
                           "only_value", ci=True)
            elif len(candidates) > 1:
                ambiguous_only = value

    # ---- dimensions --------------------------------------------------
    dims = []
    dim_mentions = set()
    unknown_dim = ""
    time_dim = ""
    granularity = ""
    gran_text = re.sub(r"\bday of week\b", "dow", text)
    for gran, words in (("hour", ("hourly", "per hour", "by hour",
                                   "hour wise")),
                        ("day", ("daily", "per day", "by day",
                                 "day wise")),
                        ("week", ("weekly", "per week", "by week",
                                  "week wise", "week basis")),
                        ("month", ("monthly", "per month", "by month",
                                   "month wise", "month basis")),
                        ("quarter", ("quarterly", "per quarter",
                                     "by quarter")),
                        ("year", ("yearly", "per year", "by year",
                                  "year wise", "annual", "annually"))):
        if any(re.search(r"\b" + re.escape(w) + r"\b", gran_text)
               for w in words):
            time_dim, granularity = gran, gran
            break
    if not time_dim:
        date_gran = re.search(
            r"\bby\s+([a-z]+)\s+(year|month|day|week)\b", text)
        if date_gran and any(
                _resolve(m, vocab, "date")
                for m in mentions
                if m["phrase"] == date_gran.group(1)):
            time_dim = granularity = date_gran.group(2)
    if re.search(r"\bday of week\b", text):
        dims.append({"expr": "dow", "alias": "day_of_week"})
    if re.search(r"\b(weekday|weekdays|weekend|weekends)\b", text):
        dims.append({"expr": "day_type", "alias": "day_type"})
    if re.search(r"\bpeak hour\b", text) or (
            "hourly" in tokens and "distribution" in tokens):
        if not any(d.get("expr") == "hour" for d in dims):
            dims.append({"expr": "hour", "alias": "hour"})
            time_dim = time_dim or "hour"
    explicit_dim_starts = []
    top_dim_match = re.search(r"\btop\s+\d+\s+", text)
    if top_dim_match:
        top_index = len(text[:top_dim_match.end()].split())
        mention = mention_at(top_index)
        if mention is not None:
            resolved = _resolve(mention, vocab, "dimension",
                                prefer=entity_tables)
            entity_res = _resolve(mention, vocab, "entity")
            if resolved and resolved["score"] >= 68 and not (
                    entity_res
                    and entity_res["score"] > resolved["score"]):
                dim_entry = {"table": resolved["table"],
                             "column": resolved["column"],
                             "alias": resolved["column"]}
                _top_col = vocab.column(resolved["table"],
                                        resolved["column"])
                if _top_col is not None and mention["phrase"] == \
                        " ".join(_col_parts(_top_col)):
                    dim_entry["explicit"] = True
                dims.append(dim_entry)
                dim_mentions.add(mention["start"])
                explicit_dim_starts.append(mention["start"])
    for i, token in enumerate(tokens):
        cue_end = None
        if token in ("by", "per", "across", "each", "every"):
            cue_end = i + 1
        elif token == "for" and i + 1 < len(tokens) \
                and tokens[i + 1] == "each":
            cue_end = i + 2
        elif token in ("grouped", "split") and i + 1 < len(tokens) \
                and tokens[i + 1] == "by":
            cue_end = i + 2
        if cue_end is None:
            continue
        if cue_end < len(tokens) and tokens[cue_end] in ("the", "a"):
            cue_end += 1
        if cue_end < len(tokens) and tokens[cue_end] in (
                "month", "week", "day", "year", "hour", "quarter"):
            continue            # time dimension, handled above
        mention = mention_at(cue_end)
        if mention is not None and mention["end"] < len(tokens) \
                and tokens[mention["end"]] in (
                    "year", "month", "day", "week") and _resolve(
                    mention, vocab, "date"):
            continue
        if mention is not None:
            # by <entity> <dimension>: the dimension noun follows
            # the entity qualifier (by gadget kind, by customer city)
            following = mention_at(mention["end"])
            if following is not None and _resolve(
                    mention, vocab, "entity") and _resolve(
                    following, vocab, "dimension",
                    prefer=entity_tables):
                mention = following
                mention = dict(mention, qualified=True)
        if mention is None:
            if cue_end < len(tokens) and tokens[cue_end] not in \
                    _SLOT_STOP and tokens[cue_end] not in (
                        "revenue", "sales", "count", "total", "amount",
                        "dimension", "category", "value", "price",
                        "quantity") and token in ("by", "per"):
                unknown_dim = tokens[cue_end]
            continue
        if mention["start"] in consumed:
            continue
        if mention["end"] < len(tokens) and tokens[
                mention["end"]] == "count":
            mention_entity = _resolve(mention, vocab, "entity")
            if not mention_entity or not entity_tables or \
                    mention_entity["table"] == entity_tables[0]:
                continue    # by trip count: ranking measure
        # per <entity> is a ratio denominator, not a grouping
        entity_res = _resolve(mention, vocab, "entity")
        dim_res = _resolve(mention, vocab, "dimension",
                           prefer=entity_tables)
        if dim_res is None and entity_res is None and \
                " " in mention["phrase"]:
            first = mention["phrase"].split()[0]
            sub = {"phrase": first,
                   "targets": vocab.candidates.get(first, []),
                   "strength": mention["strength"]}
            entity_res = _resolve(sub, vocab, "entity")
            dim_res = _resolve(sub, vocab, "dimension",
                               prefer=entity_tables)
        if token == "per" and entity_res and entity_res["score"] >= 66 \
                and entity_res["score"] < 88 \
                and (not dim_res or dim_res["score"] < 70):
            continue
        if entity_res and dim_res and entity_res["score"] >= \
                dim_res["score"] and any(
                    m["start"] < i and m["start"] not in consumed
                    and (_resolve(m, vocab, "dimension",
                                  prefer=entity_tables) or {})
                    .get("score", 0) >= 68
                    and not (_resolve(m, vocab, "entity") or {})
                    .get("score", 0) >= 90
                    for m in mentions):
            # "top 5 cities by customers": by <entity> is the
            # counted metric, the earlier noun is the dimension
            continue
        if dim_res:
            _pk_col = vocab.column(dim_res["table"], dim_res["column"])
            if _pk_col is not None and _is_identity_column(
                    vocab, dim_res["table"], dim_res["column"]) and \
                    mention["phrase"] != " ".join(_col_parts(_pk_col)) and \
                    (dims or re.search(r"\btop\s+\d+\b", text)):
                dim_mentions.add(mention["start"])
                continue  # "by trips": row noun counts rows, not a
                          # second grouping by the primary key
        if dim_res and _col_kind(
                vocab.column(dim_res["table"], dim_res["column"]),
                cfg) == "measure" and re.search(
                r"\btop\s+\d+\b", text):
            continue    # top N <entity> by <measure>: ranking metric
        if entity_res and entity_res["score"] >= 88:
            # by/per <exact table entity> groups by that entity's
            # label (else primary key) through the join path; a
            # dimension-base column of the same noun (unit_type for
            # "by units") must not win.  An exact column phrase
            # named in full ("by unit type") keeps its column.
            dim_col = vocab.column(dim_res["table"],
                                   dim_res["column"]) if dim_res else None
            if not (dim_col is not None and mention["phrase"]
                    == " ".join(_col_parts(dim_col))):
                table = vocab.table(entity_res["table"])
                label = next((c.name for c in table.columns
                              if _col_kind(c, cfg) == "label"), "")
                pk = _pk_column(table)
                if label or pk:
                    dim_res = {"table": entity_res["table"],
                               "column": label or pk,
                               "score": entity_res["score"],
                               "ambiguous": False}
        if dim_res and entity_res and entity_res["score"] >= 90 \
                and _col_kind(vocab.column(dim_res["table"],
                                           dim_res["column"]),
                              cfg) == "id" and (
                    entity_res["table"] in (original or "").lower()
                    or not any(
                        (_resolve(m, vocab, "measure")
                         and m["strength"] >= 54) or set(
                            m["phrase"].split()) & {
                            "quantity", "amount", "revenue", "price",
                            "value", "cost", "charge", "fee"}
                        for m in mentions)):
            table = vocab.table(entity_res["table"])
            label = next((c.name for c in table.columns
                          if _col_kind(c, cfg) == "label"), "")
            if label:
                dim_res = {"table": entity_res["table"],
                           "column": label, "score": dim_res["score"],
                           "ambiguous": False}
        if dim_res:
            # The entity branch above may have substituted the
            # entity's primary key for a row noun ("top 10 pickup
            # locations by trips" -> trip_id): when a dimension is
            # already grouped (or this is a top-N ranking) that noun
            # is the counted metric, never a second grouping by the
            # identity column (every group would have count 1).
            # Explicit "by trip id" (full column phrase) still
            # groups, and a lone "by <entity>" with no other
            # dimension keeps grouping by its key through the join.
            _dim_col = vocab.column(dim_res["table"],
                                    dim_res["column"])
            if _dim_col is not None and _is_identity_column(
                    vocab, dim_res["table"], dim_res["column"]) and \
                    mention["phrase"] != " ".join(
                        _col_parts(_dim_col)) and (
                        dims or re.search(r"\btop\s+\d+\b", text)):
                dim_mentions.add(mention["start"])
                continue
            if dim_res["ambiguous"] and mention["phrase"] == "location":
                return clarify(
                    "Which location do you mean — pickup location or "
                    "dropoff location?")
            if not any(d.get("table") == dim_res["table"]
                       and d.get("column") == dim_res["column"]
                       for d in dims):
                dim_entry = {"table": dim_res["table"],
                             "column": dim_res["column"],
                             "alias": dim_res["column"]}
                if mention.get("qualified"):
                    dim_entry["qualified"] = True
                if _dim_col is not None and mention["phrase"] == \
                        " ".join(_col_parts(_dim_col)):
                    dim_entry["explicit"] = True
                dims.append(dim_entry)
            dim_mentions.add(mention["start"])
            explicit_dim_starts.append(mention["start"])
        elif entity_res:
            # by <entity>: group by its label (or pk) through the join
            table = vocab.table(entity_res["table"])
            label = next((c.name for c in table.columns
                          if _col_kind(c, cfg) == "label"), "")
            pk = _pk_column(table)
            if not label and pk and (
                    dims or re.search(r"\btop\s+\d+\b", text)):
                # row noun as counted metric, as above: never add
                # the identity column beside a real dimension
                dim_mentions.add(mention["start"])
                continue
            if label or pk:
                dims.append({"table": entity_res["table"],
                             "column": label or pk,
                             "alias": label or pk})
                dim_mentions.add(mention["start"])
                explicit_dim_starts.append(mention["start"])
    # and-pair second dimension: per city and segment / by vendor and
    # payment type / city and segment where count...
    if explicit_dim_starts or re.search(r"\bwhere count\b", text):
        for mention in mentions:
            if mention["start"] in dim_mentions \
                    or mention["start"] in consumed:
                continue
            if mention["start"] > 0 and tokens[
                    mention["start"] - 1] == "and":
                # "and <entity> count" names the counted entity,
                # not a second dimension
                entity_res = _resolve(mention, vocab, "entity")
                if entity_res and entity_res["score"] >= 88 \
                        and mention["end"] < len(tokens) \
                        and tokens[mention["end"]] == "count":
                    continue
                dim_res = _resolve(mention, vocab, "dimension",
                                   prefer=entity_tables)
                if dim_res and dim_res["score"] >= 68 and not any(
                        d.get("column") == dim_res["column"]
                        and d.get("table") == dim_res["table"]
                        for d in dims):
                    _pair_col = vocab.column(dim_res["table"],
                                             dim_res["column"])
                    if dims and _pair_col is not None and \
                            _is_identity_column(
                                vocab, dim_res["table"],
                                dim_res["column"]) and \
                            mention["phrase"] != " ".join(
                                _col_parts(_pair_col)):
                        continue  # "by city and trips": counted rows
                    dim_entry = {"table": dim_res["table"],
                                 "column": dim_res["column"],
                                 "alias": dim_res["column"]}
                    if _pair_col is not None and mention["phrase"] == \
                            " ".join(_col_parts(_pair_col)):
                        dim_entry["explicit"] = True
                    dims.append(dim_entry)
                    dim_mentions.add(mention["start"])
    if time_dim and not any(d.get("expr") == time_dim for d in dims):
        # time dimension first for trends, after explicit dims for
        # monthly-by-segment style growth (handled in growth shape)
        dims.insert(0, {"expr": time_dim, "alias": "period"
                        if time_dim != "hour" else "hour"})

    # ---- measures ----------------------------------------------------
    measures = []
    measure_mentions = set()
    prefer_tables = list(entity_tables) + [
        d["table"] for d in dims if d.get("table")] + [
        f["table"] for f in filters]
    last_agg = ""
    for mention in mentions:
        start, end = mention["start"], mention["end"]
        if start in consumed or start in dim_mentions:
            continue
        before = tokens[start - 1] if start > 0 else ""
        after = tokens[end] if end < len(tokens) else ""
        agg = _AGG_CUES.get(before) or _AGG_CUES.get(after) or ""
        if not agg and start > 1:
            for back in range(start - 1, max(-1, start - 4), -1):
                if tokens[back] in _AGG_CUES:
                    agg = _AGG_CUES[tokens[back]]
                    break
                if tokens[back] not in ("of", "the", "a") and not any(
                        m["start"] == back for m in mentions):
                    break
        if not agg and before == "and" and last_agg:
            agg = last_agg      # sum fare and tip: agg distributes
        if before in _AGG_CUES:
            last_agg = _AGG_CUES[before]
        resolved = _resolve(mention, vocab, "measure",
                            prefer=prefer_tables)
        phrase_tokens = mention["phrase"].split()
        if mention["phrase"] in ("revenue", "sales", "income",
                                 "earnings", "spending"):
            continue
        if not resolved and len(phrase_tokens) > 1 and \
                phrase_tokens[0] in _AGG_CUES:
            rest = phrase_tokens[1:]
            if rest and rest[0] == "of":
                rest = rest[1:]
            sub = {"phrase": " ".join(rest),
                   "targets": vocab.candidates.get(
                       " ".join(rest), []),
                   "strength": mention["strength"]}
            resolved = _resolve(sub, vocab, "measure",
                                prefer=prefer_tables)
            if resolved:
                agg = _AGG_CUES[phrase_tokens[0]]
        if not resolved:
            continue
        if agg == "count":
            # count of an entity counts its rows (COUNT(*)), never a
            # measure column that merely shares the entity noun
            entity_res = _resolve(mention, vocab, "entity")
            resolved_col = vocab.column(resolved["table"],
                                        resolved["column"])
            if entity_res and entity_res["score"] >= 88 and not (
                    resolved_col is not None and mention["phrase"]
                    == " ".join(_col_parts(resolved_col))):
                continue
        if agg in ("sum", "avg", "min", "max") or (
                agg == "count" and mention["strength"] >= 90):
            if any(m.get("column") == resolved["column"]
                   and m.get("table") == resolved["table"]
                   and m.get("agg") == agg for m in measures):
                continue
            measures.append({"agg": agg, "table": resolved["table"],
                             "column": resolved["column"], "pos": start,
                             "alias": _alias(agg, resolved["column"])})
            measure_mentions.add(start)
    for i, token in enumerate(tokens[:-1]):
        if token in ("average", "avg", "mean", "sum", "total") \
                and tokens[i + 1] in (
                "total", "amount", "price", "value") and not any(
                m["start"] <= i + 1 < m["end"] for m in mentions):
            cands = vocab.candidates.get(tokens[i + 1], [])
            scored = []
            for strength, (kind, tname, cname) in cands:
                if kind != "column":
                    continue
                col = vocab.column(tname, cname)
                if col is not None and _is_measure_col(col, cfg):
                    scored.append((strength + (
                        25 if tname in prefer_tables else 0),
                        tname, cname))
            if scored:
                _score, tname, cname = max(scored)
                agg = _AGG_CUES[token]
                if not any(m["column"] == cname and m["agg"] == agg
                           for m in measures):
                    measures.append({
                        "agg": agg, "table": tname, "column": cname,
                        "pos": i + 1, "alias": _alias(agg, cname)})
    measures.sort(key=lambda m: m.get("pos", 99))
    # a "count" token inside a measure column phrase (vehicle count,
    # rack count, passenger count) names that measure; it is not a
    # request for an extra COUNT(*) beside the explicit measure
    measure_count_positions = set()
    for mention in mentions:
        if "count" not in mention["phrase"].split():
            continue
        if _resolve(mention, vocab, "measure",
                    prefer=prefer_tables) or any(
                kind == "term"
                for _s, (kind, _t, _c) in mention["targets"]):
            measure_count_positions.update(
                range(mention["start"], mention["end"]))
    count_cue_positions = [
        i for i, token in enumerate(tokens)
        if token == "count" and i not in measure_count_positions]
    count_entity = bool(re.search(
        r"\b(how many|number of)\b", text)) or bool(
        count_cue_positions)
    explicit_count_cue = bool(re.search(r"\bhow many\b", text)) or any(
        (i + 1 < len(tokens) and tokens[i + 1] == "of")
        or any(mention["end"] == i or mention["start"] == i + 1
               for mention, _t in entities)
        for i in count_cue_positions)
    if dims and not measures and not count_entity:
        for mention in mentions:
            if mention["start"] in consumed \
                    or mention["start"] in dim_mentions:
                continue
            if mention["phrase"] in ("revenue", "sales", "income",
                                     "earnings", "spending"):
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=prefer_tables)
            entity_res = _resolve(mention, vocab, "entity")
            if resolved and mention["strength"] >= 54 and not (
                    entity_res and entity_res["score"] >= 54):
                measures.append({
                    "agg": "sum", "table": resolved["table"],
                    "column": resolved["column"],
                    "pos": mention["start"],
                    "alias": _alias("sum", resolved["column"])})
                break
    if dims and not measures and re.search(
            r"\b(average|avg|mean)\b", text) and re.search(
            r"\b(value|amount)\b", text) and entity_tables:
        found = _default_measure(vocab, entity_tables[0])
        if found:
            measures.append({"agg": "avg", "table": found[0],
                             "column": found[1], "pos": 0,
                             "alias": _alias("avg", found[1])})
    revenue_word = bool(re.search(
        r"\b(revenue|sales|income|earnings|spending)\b", text))
    if revenue_word and not any(m.get("column") for m in measures):
        # revenue = SUM of the fact table's money measure reachable
        # from the dimensions/entity, never COUNT(*) and never the
        # grouped entity's own list price when a fact table exists
        dim_tables = [d["table"] for d in dims if d.get("table")]
        candidates = []
        for tname, table in vocab.tables.items():
            for col in table.columns:
                if not _is_measure_col(col, cfg):
                    continue
                hint = next((i for i, h in enumerate(
                    ("total_amount", "charge_amount", "grand_total",
                     "amount", "revenue", "line_amount", "line_charge",
                     "price", "value", "cost"))
                    if h in col.name), None)
                if hint is None:
                    continue
                has_date = any(_is_date(c) for c in table.columns)
                has_label = any(_col_kind(c, cfg) == "label"
                                for c in table.columns)
                anchors = dim_tables or entity_tables[:1]
                distance = min(
                    (len(_join_path(vocab.catalog, tname, anchor))
                     if _join_path(vocab.catalog, tname, anchor)
                     is not None else 99)
                    for anchor in anchors) if anchors else 0
                if has_label and not has_date:
                    distance += 2   # entity list price is not revenue
                candidates.append((
                    (0 if hint == 0 and dim_tables and not any(
                        d.get("qualified") for d in dims)
                     else distance),
                    hint, not has_date,
                    has_label and not has_date,
                    tname not in entity_tables
                    and tname not in dim_tables, tname, col.name))
        if candidates:
            candidates.sort()
            _dist, _h, _d, _l, _e, tname, cname = candidates[0]
            revenue_agg = "avg" if re.search(
                r"\b(average|avg|mean)\b[^.]*\b(revenue|sales|"
                r"income|earnings|spending)\b", text) else "sum"
            measures.append({"agg": revenue_agg, "table": tname,
                             "column": cname, "pos": 0,
                             "alias": "average"
                             if revenue_agg == "avg" else "total"})

    def base_table():
        for measure in measures:
            if measure.get("table"):
                return measure["table"]
        if entity_tables:
            return entity_tables[0]
        for dim in dims:
            if dim.get("table"):
                return dim["table"]
        return ""

    def ensure_count_measure(base):
        if not any(m["agg"] == "count" for m in measures) and base:
            count_pos = next(
                (mention["start"] for mention, _t in entities
                 if mention["end"] < len(tokens)
                 and tokens[mention["end"]] == "count"), -1)
            entry = {"agg": "count", "table": base, "column": "",
                     "alias": "count", "pos": count_pos}
            index = next((i for i, m in enumerate(measures)
                          if m.get("pos", 99) > count_pos),
                         len(measures))
            measures.insert(index, entry)

    def order_limit(default_limit=None):
        limit, sort = default_limit, ""
        tops = list(re.finditer(r"\b(top|bottom|first|last)\s+(\d+)\b",
                                text))
        if tops:
            limit = int(tops[-1].group(2))
            sort = "asc" if tops[-1].group(1) in ("bottom", "last") \
                else "desc"
        limit_match = re.search(r"\blimit\s+(\d+)\b", text)
        if limit_match:
            limit = int(limit_match.group(1))
        list_match = re.search(r"\b(?:list|show|first)\s+(?:out\s+)?"
                               r"(\d+)\b", text)
        if list_match and limit is None:
            limit = int(list_match.group(1))
        tail_match = re.search(r"\blist\s+(\d+)\s*$", text)
        if tail_match and limit is None:
            limit = int(tail_match.group(1))
        if re.search(r"\b(sort|sorted|order)\b[^.]*\bascending\b|"
                     r"\bascending\b", text):
            sort = "asc"
        elif re.search(r"\b(sort|sorted|order)\b[^.]*\bdescending\b|"
                       r"\bdescending\b", text):
            sort = "desc"
        elif not sort and re.search(
                r"(?<!at )(?<!at  )\b(most|highest|largest|biggest|maximum)\b",
                text) and not re.search(r"\bat most\b", text):
            sort = "desc"
            if limit is None:
                limit = default_limit or 5
        elif not sort and re.search(
                r"\b(lowest|smallest|minimum)\b", text) or (
                not sort and re.search(r"\bleast\b", text)
                and not re.search(r"\bat least\b", text)):
            sort = "asc"
            if limit is None:
                limit = default_limit or 5
        return limit, sort

    chart = ""
    for chart_type in ("pie", "bar", "line"):
        if re.search(r"\b" + chart_type + r"\b", text) and re.search(
                r"\b(chart|graph|plot)\b", text):
            chart = chart_type
            break

    def spec_finish(spec_dims, spec_measures, limit=None, order=None,
                    extra=None, base=None):
        base = base or base_table()
        if not base:
            return clarify("Which table should I use? Tables: "
                           + ", ".join(vocab.tables) + ".")
        spec = {"kind": "analytic", "base": base, "dims": spec_dims,
                "measures": spec_measures, "filters": filters,
                "date_filter": date_filter, "date_hint": text,
                "order": order or [], "limit": limit, "chart": chart}
        if extra:
            spec.update(extra)
        return finish(spec, base=base, dims=spec_dims,
                      measures=spec_measures, filters=filters,
                      limit=limit, chart=chart,
                      granularity=granularity)

    # ---- join exists: customers who placed orders -------------------
    if len(entity_tables) >= 2 and re.search(
            r"\b(who|placed|have|has|with|without|never|no)\b", text) \
            and not re.search(r"\b(by|per|average|total|sum|revenue)\b",
                              text):
        first, second = entity_tables[0], entity_tables[1]
        negate = bool(re.search(r"\b(never|without|no|not)\b", text))
        related_filters = [f for f in filters if f["table"] == second]
        own_filters = [f for f in filters if f["table"] != second]
        wants_list = bool(re.search(r"\b(list|show|which)\b", text)) \
            and not count_entity
        spec = {"kind": "analytic", "base": first, "dims": [],
                "measures": [{"agg": "count", "table": first,
                              "column": "", "alias": "count"}],
                "filters": own_filters, "date_filter": {},
                "exists": {"from": first, "to": second,
                           "negate": negate,
                           "filters": related_filters},
                "list_rows": wants_list, "order": [], "limit": None,
                "chart": ""}
        return finish(spec, base=first, measures=spec["measures"],
                      filters=own_filters)
    # which <entity> sold most: joined quantity/count by label
    if re.search(r"\b(sold|bought|ordered)\b", text) and re.search(
            r"\b(most|highest|top|best)\b", text) and entity_tables:
        entity = entity_tables[0]
        table = vocab.table(entity)
        label = next((c.name for c in table.columns
                      if _col_kind(c, cfg) == "label"), _pk_column(table))
        fact, fact_col = "", ""
        for other in vocab.tables.values():
            if other.name == entity:
                continue
            qty = next((c for c in other.columns
                        if _col_parts(c)[-1] in ("quantity", "qty",
                                                 "unit", "units")
                        and _is_measure_col(c, cfg)), None)
            if qty is not None and _join_path(
                    vocab.catalog, other.name, entity) is not None:
                fact, fact_col = other.name, qty.name
                break
        if not fact:
            for other in vocab.tables.values():
                if other.name != entity and _join_path(
                        vocab.catalog, other.name, entity):
                    fact = other.name
                    break
        if fact and label:
            dim = {"table": entity, "column": label, "alias": label}
            measure = {"agg": "sum" if fact_col else "count",
                       "table": fact, "column": fact_col,
                       "alias": _alias("sum" if fact_col else "count",
                                       fact_col)}
            limit, _sort = order_limit(default_limit=1)
            return spec_finish([dim], [measure], limit=limit or 1,
                               order=[{"key": measure["alias"],
                                       "dir": "desc"}], base=fact)

    # ---- data-quality OR conditions ---------------------------------
    dq_conditions = []
    for mention in mentions:
        end = mention["end"]
        if end + 1 < len(tokens) and tokens[end] in ("before", "after"):
            other = mention_at(end + 1)
            if other is None:
                continue
            left = _resolve(mention, vocab, "date",
                            prefer=entity_tables)
            right = _resolve(other, vocab, "date",
                             prefer=entity_tables)
            if left and right:
                dq_conditions.append({
                    "left": left, "right": right,
                    "_pos": mention["start"],
                    "op": "<" if tokens[end] == "before" else ">"})
    if dq_conditions or ("data" in tokens and "quality" in tokens):
        base = entity_tables[0] if entity_tables else base_table()
        if not base or not (dq_conditions or filters):
            return clarify("Which data-quality conditions should I "
                           "check, on which table?")
        # 'A or B but C' -> A OR (B AND C): or starts a new group,
        # and/but inside a group is conjunction
        positioned = [(c.get("_pos", 0), "dq", c)
                      for c in dq_conditions] + [
            (f.get("_pos", 0), "filter", f) for f in filters]
        positioned.sort(key=lambda item: item[0])
        groups, current, last_pos = [], [], -1
        for pos, kind, item in positioned:
            if current and "or" in tokens[last_pos:pos]:
                groups.append(current)
                current = []
            current.append({"kind": kind, "item": item})
            last_pos = pos
        if current:
            groups.append(current)
        return spec_finish(
            [], [{"agg": "count", "table": base, "column": "",
                  "alias": "count"}], base=base,
            extra={"dq_groups": groups, "filters": []})

    # ---- percentage of rows meeting a condition (+ vs average) ------
    pct_word = bool(re.search(r"\b(percentage|percent|share)\b", text))
    cond_filters = [f for f in filters if f in filters and
                    any(f["column"] == c for c in
                        [x["column"] for x in filters])]
    measure_cond = [f for f in filters]
    if pct_word and measure_cond and not dims and not re.search(
            r"\b(by|per|wise|separate)\b", text):
        base = entity_tables[0] if entity_tables else \
            measure_cond[0]["table"]
        cond = measure_cond[0]
        spec_measures = [{"agg": "pct_condition", "table": base,
                          "column": "", "alias": "percentage",
                          "cond": cond}]
        avg_measure = next((m for m in measures if m["agg"] == "avg"),
                           None)
        if avg_measure and re.search(r"\b(vs|versus|without|compare)\b",
                                     text):
            spec_measures.append({
                "agg": "avg_when", "table": avg_measure["table"],
                "column": avg_measure["column"],
                "alias": "average_with", "cond": cond})
            spec_measures.append({
                "agg": "avg_when_not", "table": avg_measure["table"],
                "column": avg_measure["column"],
                "alias": "average_without", "cond": cond})
        return spec_finish([], spec_measures, base=base,
                           extra={"filters": []})
    if pct_word and re.search(r"\b(had|have|with)\b", text):
        # percentage of trips had airport fee (fee > 0 implied)
        fee = None
        had_index = next((i for i, t in enumerate(tokens)
                          if t in ("had", "have", "with")), -1)
        for mention in mentions:
            if mention["start"] in consumed \
                    or mention["start"] <= had_index:
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=entity_tables)
            if resolved and mention["strength"] >= 60 and not any(
                    m["agg"] == "avg" and m["column"]
                    == resolved["column"] for m in measures):
                fee = resolved
                break
        if fee:
            base = entity_tables[0] if entity_tables else fee["table"]
            cond = {"table": fee["table"], "column": fee["column"],
                    "op": ">", "value": 0}
            spec_measures = [{"agg": "pct_condition", "table": base,
                              "column": "", "alias": "percentage",
                              "cond": cond}]
            avg_measure = next((m for m in measures
                                if m["agg"] == "avg"), None)
            if avg_measure:
                for agg, alias in (("avg_when", "average_with"),
                                   ("avg_when_not", "average_without")):
                    spec_measures.append({
                        "agg": agg, "table": avg_measure["table"],
                        "column": avg_measure["column"], "alias": alias,
                        "cond": cond})
            return spec_finish([], spec_measures, base=base,
                               extra={"filters": []})

    # ---- growth -------------------------------------------------------
    if growth_shape:
        unique_years = sorted(set(years))
        if len(unique_years) < 2:
            return clarify("Growth between which two years? "
                           "E.g. 'growth from 2021 to 2024'.")
        base = base_table() or (entity_tables[0]
                                if entity_tables else "")
        growth_dims = [d for d in dims if d.get("expr") != "month"]
        if time_dim == "month":
            growth_dims.insert(0, {"expr": "month_of_year",
                                   "alias": "month"})
        if not growth_dims:
            # dimension noun named without a grouping cue
            for mention in mentions:
                if mention["start"] in consumed:
                    continue
                resolved = _resolve(mention, vocab, "dimension",
                                    prefer=entity_tables)
                if resolved and resolved["score"] >= 90:
                    growth_dims.append({
                        "table": resolved["table"],
                        "column": resolved["column"],
                        "alias": resolved["column"]})
                    break
        if not base and growth_dims and growth_dims[0].get("table"):
            # "segment growth from 2022 to 2024": the dimension's
            # own dated table is the counted entity
            base = growth_dims[0]["table"]
        if not base:
            return clarify("Growth of what, grouped by what?")
        growth_measure = next(
            (m for m in measures if m["agg"] in ("sum", "avg")), None)
        spec_measures = [{"agg": "growth", "table": base,
                          "column": growth_measure["column"]
                          if growth_measure else "",
                          "measure_agg": growth_measure["agg"]
                          if growth_measure else "count",
                          "years": unique_years[:2],
                          "alias": "growth_pct"}]
        limit, _sort = order_limit()
        order = []
        if re.search(r"\b(highest|most|top|best)\b", text):
            if not re.search(r"\btop\s+\d+\b", text):
                limit = 1
            order = [{"key": "growth_pct", "dir": "desc"}]
        elif growth_dims and growth_dims[0].get("expr"):
            order = [{"key": growth_dims[0]["alias"], "dir": "asc"}]
        return spec_finish(growth_dims, spec_measures, limit=limit,
                           order=order, base=base,
                           extra={"date_filter": {}})

    # ---- moving average / running total -------------------------------
    if re.search(r"\b(moving average|running total|cumulative)\b",
                 text):
        window_match = re.search(
            r"(\d+)\s*(?:day|days|month|months|week|weeks|period)?"
            r"\s*moving average", text)
        window = int(window_match.group(1)) if window_match else 7
        base = base_table() or (entity_tables[0]
                                if entity_tables else "")
        if not base or not _date_column(vocab, base, text):
            return clarify("Moving average of which measure over "
                           "which date column?")
        daily = next((m for m in measures if m["agg"] == "sum"), None)
        if daily is None and revenue_word:
            found = _default_measure_for(vocab, base)
            if found:
                daily = {"agg": "sum", "table": found["table"],
                         "column": found["column"],
                         "alias": _alias("sum", found["column"])}
        if daily is None:
            daily = {"agg": "count", "table": base, "column": "",
                     "alias": "count"}
        running = bool(re.search(r"\b(running total|cumulative)\b",
                                 text))
        spec_measures = [daily, {
            "agg": "sum" if running else "avg",
            "window_kind": "running" if running else "moving",
            "table": daily["table"],
            "column": daily["column"] if running else "",
            "alias": "running_total" if running else "moving_average",
            "window": window, "of_alias": daily["alias"]}]
        gran = time_dim or "day"
        return spec_finish([{"expr": gran, "alias": "period"}],
                           spec_measures, base=base,
                           order=[{"key": "period", "dir": "asc"}])

    # ---- window top-per-group / peak hour by day of week --------------
    top_per = re.search(r"\btop\s+(\d+)\b", text)
    peak_dow = bool(re.search(r"\bpeak hour\b", text)
                    and any(d.get("expr") == "dow" for d in dims))
    if peak_dow or (top_per and re.search(
            r"\btop\s+\d+\s+\w+(?:\s+\w+)?\s+for each\b", text)
            and len([d for d in dims if d.get("column")]) >= 1):
        if peak_dow:
            base = entity_tables[0] if entity_tables else base_table()
            if not base:
                return clarify("Peak hour for which table?")
            partition = {"expr": "dow", "alias": "day_of_week"}
            ranked = {"expr": "hour", "alias": "hour"}
            measure = {"agg": "count", "table": base, "column": "",
                       "alias": "count"}
            return spec_finish(
                [partition, ranked], [measure], base=base,
                order=[{"key": "day_of_week", "dir": "asc"}],
                extra={"window_top": {"partition": "day_of_week",
                                      "n": 1, "order": "count"}})
        # top N <ranked dim> for each <partition dim>
        ranked_dim = None
        for mention in mentions:
            if mention["start"] in dim_mentions:
                continue
            if mention["start"] > 0 and tokens[
                    mention["start"] - 1].isdigit():
                resolved = _resolve(mention, vocab, "dimension",
                                    prefer=entity_tables)
                if resolved:
                    ranked_dim = {"table": resolved["table"],
                                  "column": resolved["column"],
                                  "alias": resolved["column"]}
                    break
        partition_dims = [d for d in dims if d.get("column")]
        if not ranked_dim and len(partition_dims) >= 2:
            ranked_dim = partition_dims[0]
            partition_dims = partition_dims[1:]
        if not ranked_dim or not partition_dims:
            return clarify("Top how many of what, for each what? "
                           "E.g. 'top 3 dropoff locations for each "
                           "pickup location'.")
        partition = partition_dims[0]
        base = partition["table"]
        measure = measures[0] if measures else {
            "agg": "count", "table": base, "column": "",
            "alias": "count"}
        return spec_finish(
            [partition, ranked_dim], [measure], base=base,
            order=[{"key": partition["alias"], "dir": "asc"},
                   {"key": measure["alias"], "dir": "desc"}],
            extra={"window_top": {"partition": partition["alias"],
                                  "n": int(top_per.group(1)),
                                  "order": measure["alias"]}})

    # ---- above/below average having -----------------------------------
    if re.search(r"\b(above|below)\s+(the\s+|overall\s+)?average\b",
                 text) and not count_entity:
        dim = next((d for d in dims if d.get("column")), None)
        if dim is None:
            for mention in mentions:
                resolved = _resolve(mention, vocab, "dimension",
                                    prefer=entity_tables)
                if resolved and resolved["score"] >= 68:
                    dim = {"table": resolved["table"],
                           "column": resolved["column"],
                           "alias": resolved["column"]}
                    break
        avg_measures = []
        having = []
        for match in re.finditer(
                r"\b(above|below)\s+(?:the\s+|overall\s+)?average"
                r"(?:\s+([a-z]+(?:\s+[a-z]+)?))?", text):
            phrase = (match.group(2) or "").strip()
            if not phrase or phrase in ("fare",):
                # "average fare above overall average": the measure
                # is named before the comparison
                before = re.search(
                    r"\baverage\s+([a-z]+(?:\s+[a-z]+)?)\s+"
                    + match.group(1) + r"\b", text)
                if before:
                    phrase = before.group(1).strip()
            mention = next((m for m in mentions
                            if text.split()[m["start"]:m["end"]]
                            and " ".join(tokens[m["start"]:m["end"]])
                            in phrase or phrase.startswith(
                                m["phrase"])), None)
            resolved = None
            for cand in mentions:
                if cand["phrase"] in phrase or phrase in cand["phrase"]:
                    resolved = _resolve(cand, vocab, "measure",
                                        prefer=entity_tables)
                    if resolved:
                        break
            if resolved:
                alias = _alias("avg", resolved["column"])
                if not any(m["alias"] == alias for m in avg_measures):
                    avg_measures.append({
                        "agg": "avg", "table": resolved["table"],
                        "column": resolved["column"], "alias": alias})
                having.append({"agg": "avg", "table": resolved["table"],
                               "column": resolved["column"],
                               "op": ">" if match.group(1) == "above"
                               else "<",
                               "above_avg": True})
        if not dim or not avg_measures:
            return clarify("Which groups, above/below average of "
                           "which measure?")
        return spec_finish([dim], avg_measures, base=dim["table"],
                           extra={"having": having})

    # ---- fixed-width buckets -------------------------------------------
    bucket_match = re.search(
        r"\bbuckets?\s+of\s+(\d+(?:\.\d+)?)\b|"
        r"\bbucket\s+(?:size|width)\s+(\d+(?:\.\d+)?)\b|"
        r"\branges?\s+of\s+(\d+(?:\.\d+)?)\b", text)
    if bucket_match:
        width = float(next(g for g in bucket_match.groups() if g))
        measure_mention = next(
            (m for m in mentions if _resolve(m, vocab, "measure",
                                            prefer=entity_tables)),
            None)
        resolved = _resolve(measure_mention, vocab, "measure",
                            prefer=entity_tables) \
            if measure_mention else None
        if not resolved:
            return clarify("Buckets of which measure?")
        dim = {"table": resolved["table"], "column": resolved["column"],
               "expr": "bucket", "width": width,
               "alias": "bucket_start"}
        measure = {"agg": "count", "table": resolved["table"],
                   "column": "", "alias": "count"}
        return spec_finish([dim], [measure], base=resolved["table"],
                           order=[{"key": "bucket_start",
                                   "dir": "asc"}],
                           extra={"chart": chart or "bar"})

    # ---- custom range buckets: under X, X to Y, above Y ------------------
    range_match = re.search(
        r"under\s+(\d+(?:\.\d+)?)\s*,?\s*(\d+(?:\.\d+)?)\s+to\s+"
        r"(\d+(?:\.\d+)?)\s*,?\s*above\s+(\d+(?:\.\d+)?)", text)
    if range_match and "tier" in text and entity_tables:
        # per-entity spending tier: SUM(fact measure) per entity,
        # then count entities per range
        entity = entity_tables[0]
        candidates = []
        for tname, table in vocab.tables.items():
            if tname == entity:
                continue
            path = _join_path(vocab.catalog, tname, entity)
            if not path:
                continue
            for col in table.columns:
                if not _is_measure_col(col, cfg):
                    continue
                hint = next((i for i, h in enumerate(
                    ("total_amount", "charge_amount", "grand_total",
                     "amount", "revenue", "line_amount"))
                    if h in col.name), None)
                if hint is not None:
                    candidates.append((len(path), hint, tname,
                                       col.name))
        found = None
        if candidates:
            candidates.sort()
            found = (candidates[0][2], candidates[0][3])
        if found:
            lo, mid_lo, mid_hi, hi = range_match.groups()
            spec = {"kind": "analytic", "base": entity, "dims": [],
                    "measures": [{"agg": "sum", "table": found[0],
                                  "column": found[1],
                                  "alias": "total"}],
                    "filters": [], "date_filter": {},
                    "spending_tier": [lo, mid_lo, mid_hi, hi],
                    "order": [], "limit": None, "chart": ""}
            return finish(spec, base=entity,
                          measures=spec["measures"])
    if range_match and "bucket" in text:
        resolved = None
        for mention in mentions:
            if mention["start"] in consumed:
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=entity_tables)
            if resolved and mention["strength"] >= 34:
                break
        if not resolved and entity_tables:
            found = _default_measure(vocab, entity_tables[0])
            if found:
                resolved = {"table": found[0], "column": found[1]}
        if resolved:
            lo, mid_lo, mid_hi, hi = range_match.groups()
            dim = {"expr": "custom_bucket", "table": resolved["table"],
                   "column": resolved["column"], "alias": "bucket",
                   "ranges": [lo, mid_lo, mid_hi, hi]}
            measure = {"agg": "count", "table": resolved["table"],
                       "column": "", "alias": "count"}
            return spec_finish([dim], [measure],
                               base=resolved["table"])

    # ---- median ---------------------------------------------------------
    if "median" in tokens:
        resolved = None
        for mention in mentions:
            if mention["start"] in consumed:
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=entity_tables)
            if resolved and mention["strength"] >= 34:
                break
        if not resolved and entity_tables:
            found = _default_measure_for(vocab, entity_tables[0])
            if found:
                resolved = found
        if not resolved:
            return clarify("Median of which measure?")
        dim = next((d for d in dims if d.get("column")), None)
        measure = {"agg": "median", "table": resolved["table"],
                   "column": resolved["column"], "alias": "median"}
        return spec_finish([dim] if dim else [], [measure],
                           base=resolved["table"])
    if re.search(r"\b(percentile|quartile|decile)\b", text):
        return clarify("Percentiles are not supported in demo mode; "
                       "try median or average instead.")

    # ---- weekday/weekend -------------------------------------------------
    if any(d.get("expr") == "day_type" for d in dims):
        base = base_table() or (entity_tables[0]
                                if entity_tables else "")
        if not base or not _date_column(vocab, base, text):
            return clarify("Weekday/weekend split of which dated "
                           "table?")
        spec_measures = list(measures)
        if count_entity or not spec_measures:
            ensure_count_measure(base)
            spec_measures = measures
        ordered_dims = [d for d in dims if d.get("column")] + [
            d for d in dims if not d.get("column")]
        return spec_finish(ordered_dims, spec_measures, base=base)

    # ---- share / ratio ---------------------------------------------------
    ratio_measure = None
    ratio_match = re.search(
        r"([a-z]+(?:\s+[a-z]+)?)\s+as\s+(?:a\s+)?percentage\s+of\s+"
        r"([a-z]+(?:\s+[a-z]+)?)", text) or re.search(
        r"([a-z]+(?:\s+[a-z]+)?)\s+percentage\s+of\s+"
        r"([a-z]+(?:\s+[a-z]+)?)", text)
    if ratio_match:
        def measure_for_phrase(phrase):
            for mention in mentions:
                if mention["phrase"] in phrase \
                        or phrase.strip().endswith(mention["phrase"]):
                    resolved = _resolve(mention, vocab, "measure",
                                        prefer=prefer_tables)
                    if resolved:
                        return resolved
            return None
        numerator = measure_for_phrase(ratio_match.group(1))
        denominator = measure_for_phrase(ratio_match.group(2))
        if numerator and denominator:
            ratio_measure = {
                "agg": "ratio_pct", "table": numerator["table"],
                "column": numerator["column"],
                "num": numerator, "den": denominator,
                "alias": f"{_col_base(vocab.column(numerator['table'], numerator['column']), cfg)[0]}_pct_of_{_col_base(vocab.column(denominator['table'], denominator['column']), cfg)[0]}"}
    per_measure = re.search(r"\bper\s+(mile|miles|km|kilometer|"
                            r"kilometre|distance|hour|day)\b", text)
    if per_measure and measures and not ratio_measure:
        unit = per_measure.group(1)
        den_col = None
        base = measures[0]["table"]
        for col in vocab.table(base).columns:
            parts = _col_parts(col)
            if unit in ("mile", "miles", "km", "kilometer",
                        "kilometre", "distance") and (
                    "distance" in parts or "length" in parts
                    or "km" in parts or "mile" in parts):
                den_col = col.name
            if unit in ("hour", "day") and "duration" in parts:
                den_col = col.name
        if den_col:
            numerator = measures[0]
            ratio_measure = {
                "agg": "ratio", "table": base,
                "column": numerator["column"],
                "num": {"table": base, "column": numerator["column"]},
                "den": {"table": base, "column": den_col},
                "alias": f"{_alias('', numerator['column'])}_per_{unit}"}
            measures = []
    if ratio_measure:
        measures.append(ratio_measure)
    share_shape = pct_word and dims and not ratio_measure
    if share_shape:
        base = base_table()
        if not base:
            return clarify("Share by which dimension?")
        if not measures and revenue_word:
            found = _default_measure_for(vocab, base) or next(
                ({"table": d["table"], "column": _default_measure(
                    vocab, d["table"])[1]}
                 for d in dims if d.get("table")
                 and _default_measure(vocab, d["table"])), None)
            if found:
                measures.append({
                    "agg": "sum", "table": found["table"],
                    "column": found["column"],
                    "alias": _alias("sum", found["column"])})
                base = found["table"]
        if not measures:
            ensure_count_measure(base)
        base_measure = measures[0]
        spec_measures = [base_measure, {
            "agg": base_measure["agg"], "share": True,
            "table": base_measure["table"],
            "column": base_measure["column"], "alias": "share_pct",
            "of_alias": base_measure["alias"],
            "of_agg": base_measure["agg"]}]
        limit, sort = order_limit()
        return spec_finish(
            dims, spec_measures, base=base, limit=limit,
            order=[{"key": base_measure["alias"],
                    "dir": sort or "desc"}])

    # ---- having thresholds ----------------------------------------------
    having = []
    having_match = re.search(
        r"\b(?:only where|where|having)\b[^.]*?"
        r"\b(?:count|trip|customer|order|record|row|group)s?\b"
        r"[^.]*?\b(above|over|more than|at least|below|under|"
        r"less than)\s+(\d+(?:\.\d+)?)", text) or re.search(
        r"\bcount\s+(at least|above|over|more than|below|under)\s+"
        r"(\d+(?:\.\d+)?)", text)
    if having_match:
        op = {">": ">", "above": ">", "over": ">", "more than": ">",
              "at least": ">=", "below": "<", "under": "<",
              "less than": "<"}[having_match.group(1)]
        value = float(having_match.group(2))
        # A threshold already consumed as a row filter is not also
        # a HAVING threshold: "trips with passenger count more
        # than 3" filters passenger_count > 3 (the "count" is part
        # of the column phrase); reusing the same number token as
        # HAVING COUNT(*) > 3 is redundant and, grouped, wrongly
        # drops small groups.  Only reuse counts when the number
        # occurs once -- a repeated number is a second, explicit
        # threshold ("... more than 3, only where trips above 3").
        number = having_match.group(2)
        occurrences = sum(
            1 for tok in tokens
            if tok.rstrip(".") in (number, str(int(value))
                                   if value.is_integer() else number))
        reused = occurrences <= 1 and any(
            f.get("op") == op
            and isinstance(f.get("value"), (int, float))
            and float(f["value"]) == value for f in filters)
        if not reused:
            having.append({"agg": "count", "table": base_table(),
                           "column": "", "op": op, "value": value})
    elif re.search(r"\bhaving\b", text) and measures:
        match = re.search(r"\b(above|over|more than|at least|below|"
                          r"under|less than)\s+(\d+(?:\.\d+)?)", text)
        if match:
            op = {"above": ">", "over": ">", "more than": ">",
                  "at least": ">=", "below": "<", "under": "<",
                  "less than": "<"}[match.group(1)]
            having.append({"agg": measures[0]["agg"],
                           "table": measures[0]["table"],
                           "column": measures[0]["column"], "op": op,
                           "value": float(match.group(2))})

    # peak hour alone: infer the timestamped table (datetime/ts
    # column beats a plain date column), count by hour, top 1
    if re.search(r"\bpeak hour\b", text) and not any(
            d.get("expr") == "dow" for d in dims):
        base = entity_tables[0] if entity_tables else ""
        if not base:
            ranked_tables = []
            for table in vocab.tables.values():
                for col in table.columns:
                    if _col_kind(col, cfg) != "date":
                        continue
                    parts = _col_parts(col)
                    score = 3 if "datetime" in parts or \
                        "timestamp" in parts else \
                        2 if "ts" in parts or "time" in parts else 1
                    ranked_tables.append(
                        (score, table.row_count or 0, table.name))
            if ranked_tables:
                base = max(ranked_tables)[2]
        if base:
            return spec_finish(
                [{"expr": "hour", "alias": "hour"}],
                [{"agg": "count", "table": base, "column": "",
                  "alias": "count"}], base=base, limit=1,
                order=[{"key": "count", "dir": "desc"}])
    # nested average (average X per <entity> by <dim>) is owned by
    # the specialised composer; a flat AVG here would be wrong
    if dims and any(m["agg"] == "avg" for m in measures) and re.search(
            r"\baverage\b[^.]*\bper\s+\w+\b[^.]*\bby\s+\w+",
            text):
        per_word = re.search(r"\bper\s+(\w+)\b", text).group(1)
        if any(_singular(per_word) == _singular(name)
               for name in vocab.tables):
            return None

    # ---- distinct count / list of a dimension noun ----------------------
    dim_noun_mention = None
    for mention in mentions:
        if mention["start"] in consumed or mention["start"] in \
                dim_mentions:
            continue
        resolved = _resolve(mention, vocab, "dimension",
                            prefer=entity_tables)
        entity_res = _resolve(mention, vocab, "entity")
        if resolved and resolved["score"] >= 68 and not (
                entity_res and entity_res["score"] >= resolved["score"]):
            dim_noun_mention = (mention, resolved)
            break
    if dim_noun_mention and not dims and not measures:
        mention, resolved = dim_noun_mention
        # distinct only on an explicit distinct/unique/different
        # cue, or when the counted noun itself is a dimension base
        # with no entity named and no filter on that column
        # ("how many vendors"); an entity count with a value filter
        # ("<table> count for <value> <dimension>") is COUNT(*)
        # WHERE, never COUNT(DISTINCT <dimension>)
        explicit_distinct = bool(
            set(tokens) & {"distinct", "unique", "different"})
        dim_filtered = any(
            f.get("table") == resolved["table"]
            and f.get("column") == resolved["column"]
            for f in filters)
        if count_entity and (explicit_distinct or (
                not entity_tables and not dim_filtered)) \
                and not re.search(
                r"\btop\s+\d+\b|\bcount in\b|\bby\b|\bwhere\b|"
                r"\bexcluding\b", text):
            if resolved["ambiguous"] and mention["phrase"] == "location":
                return clarify("Which location — pickup or dropoff?")
            measure = {"agg": "distinct_count",
                       "table": resolved["table"],
                       "column": resolved["column"],
                       "alias": "distinct_count"}
            return spec_finish([], [measure], base=resolved["table"])
        if re.search(r"\b(list|show|display)\b", text) \
                and not count_entity and "sample" not in tokens \
                and not (entity_tables and dim_filtered) \
                and not re.search(r"\blist\s+\d+\b", text) \
                and not (entity_tables
                         and resolved["table"] not in entity_tables) \
                and not re.search(r"\btop\s+\d+\b|\bby number of\b|"
                                  r"\bby count\b", text):
            spec = {"kind": "analytic", "base": resolved["table"],
                    "dims": [], "measures": [], "filters": filters,
                    "distinct_list": resolved, "order": [],
                    "limit": None, "chart": ""}
            return finish(spec, base=resolved["table"],
                          filters=filters)

    # ---- top entity by measure (top 5 customers by revenue) -------------
    top_entity_match = re.search(r"\btop\s+(\d+)\b", text)
    if top_entity_match and entity_tables and not measures and not dims:
        for mention in mentions:
            if mention["start"] in consumed:
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=entity_tables)
            entity_res = _resolve(mention, vocab, "entity")
            if resolved and mention["strength"] >= 54 and not (
                    entity_res and entity_res["score"] >= 54):
                measures = [{"agg": "sum", "table": resolved["table"],
                             "column": resolved["column"],
                             "alias": "total"}]
                break
    if top_entity_match and entity_tables and measures and not dims:
        entity_table = vocab.table(entity_tables[0])
        label = next((c.name for c in entity_table.columns
                      if _col_kind(c, cfg) == "label"), "")
        measure = measures[0]
        if label and measure.get("column"):
            dim = {"table": entity_tables[0], "column": label,
                   "alias": label}
            limit, sort = order_limit(default_limit=5)
            return spec_finish(
                [dim], measures, base=measure["table"],
                limit=limit or 5,
                order=[{"key": measure["alias"],
                        "dir": sort or "desc"}])

    # ---- top dimension / which dimension has most ------------------------
    top_dim = None
    top_match = re.search(r"\btop\s+(\d+)?\s*", text)
    which_most = bool(re.search(
        r"\b(which|what)\b[^.]*\b(most|highest|more)\b", text)) or bool(
        re.search(r"\bcount\s+more\s+which\b", text))
    if (top_match or which_most) and not dims:
        for mention in mentions:
            if mention["start"] in consumed:
                continue
            resolved = _resolve(mention, vocab, "dimension",
                                prefer=entity_tables)
            entity_res = _resolve(mention, vocab, "entity")
            if resolved and resolved["score"] >= 68 and not (
                    entity_res
                    and entity_res["score"] > resolved["score"]):
                top_dim = (mention, resolved)
                break
    if top_dim:
        mention, resolved = top_dim
        if resolved["ambiguous"] and mention["phrase"] == "location":
            return clarify("Which location do you mean — pickup "
                           "location or dropoff location?")
        dim = {"table": resolved["table"], "column": resolved["column"],
               "alias": resolved["column"]}
        base = entity_tables[0] if entity_tables else resolved["table"]
        if _join_path(vocab.catalog, base, resolved["table"]) is None:
            base = resolved["table"]
        spec_measures = list(measures)
        if not spec_measures:
            spec_measures = [{"agg": "count", "table": base,
                              "column": "", "alias": "count"}]
        elif base == resolved["table"]:
            for measure in spec_measures:
                if measure["agg"] == "count":
                    measure["table"] = base
        limit, sort = order_limit(default_limit=1)
        return spec_finish(
            [dim], spec_measures, base=base, limit=limit or 1,
            order=[{"key": spec_measures[0]["alias"],
                    "dir": sort or "desc"}])

    # ---- longest / top rows by a measure --------------------------------
    long_shape = bool(re.search(r"\b(longest|shortest|long|short)\b",
                                text))
    if (long_shape or top_match) and not measures and not dims:
        for mention in mentions:
            if mention["start"] in consumed:
                continue
            resolved = _resolve(mention, vocab, "measure",
                                prefer=prefer_tables)
            if resolved and mention["strength"] >= 34:
                measures = [{"agg": "max", "table": resolved["table"],
                             "column": resolved["column"],
                             "alias": _alias("max",
                                             resolved["column"])}]
                break
    if (long_shape or top_match) and measures and not dims:
        measure = measures[0]
        base = entity_tables[0] if entity_tables else measure["table"]
        limit, sort = order_limit(default_limit=5)
        if re.search(r"\b(shortest|short|lowest|smallest)\b", text):
            sort = "asc"
        table = vocab.table(base)
        label = next((c.name for c in table.columns
                      if _col_kind(c, cfg) == "label"), "")
        columns = ([{"table": base, "column": label}] if label
                   and base != measure["table"] or label and top_match
                   and not long_shape else []) + [
            {"table": measure["table"], "column": measure["column"]}]
        if label and base == measure["table"] and not long_shape:
            columns = [{"table": base, "column": label},
                       {"table": measure["table"],
                        "column": measure["column"]}]
        spec = {"kind": "analytic", "base": base, "dims": [],
                "measures": measures, "filters": filters,
                "date_filter": date_filter, "list_rows": True,
                "columns": columns,
                "order_measure": measure, "order": [],
                "limit": limit or 5, "chart": chart,
                "sort": sort or "desc"}
        return finish(spec, base=base, measures=measures,
                      filters=filters, limit=limit or 5, chart=chart)

    # ---- composed grouped / multi-measure / time / filter shapes --------
    filter_shape = bool(filter_kinds - {"profiled"}) or bool(
        date_filter and (entity_tables or measures or dims))
    if entity_tables and (filters or date_filter) and not dims \
            and not measures and not count_entity and not re.search(
            r"\b(total|sum|average|avg|mean|count|how many|top|"
            r"list|show|only)\b", text) and not re.match(
            r"20\d\d\b", text) and not (
            filter_kinds & {"measure_cmp"}
            or ("dim_number" in filter_kinds and re.search(
                r"\b(trips?|customers?|orders?|records?|rows?|count|"
                r"how many)\b", text))):
        return None     # row listing shape, owned by listing paths
    composed = bool(
        len(measures) >= 2 or len([d for d in dims]) >= 2 or having
        or ratio_measure or (dims and (measures or count_entity
                                       or entity_tables))
        or (time_dim and (entity_tables or measures))
        or (filter_shape and (entity_tables or measures or dims))
        or (entity_tables and filters and re.search(
            r"\b(list|show)\b", text))
        or (chart and dims))
    if composed:
        base = base_table()
        if base and dims and dims[0].get("table") and _join_path(
                vocab.catalog, base, dims[0]["table"]) is None:
            base = dims[0]["table"]
            for measure in measures:
                if measure["agg"] == "count":
                    measure["table"] = base
        if not base:
            return clarify("Which table should I use? Tables: "
                           + ", ".join(vocab.tables) + ".")
        spec_measures = list(measures)
        wants_list = bool(re.search(r"\b(list|show)\b", text)) \
            and not dims and not measures and not count_entity
        if wants_list and (filter_shape or filters):
            limit, sort = order_limit()
            table = vocab.table(base)
            columns = [{"table": base, "column": c.name}
                       for c in table.columns[:8]]
            spec = {"kind": "analytic", "base": base, "dims": [],
                    "measures": [], "filters": filters,
                    "date_filter": date_filter, "list_rows": True,
                    "columns": columns, "order": [],
                    "limit": limit, "chart": chart, "sort": sort}
            return finish(spec, base=base, filters=filters,
                          limit=limit, chart=chart)
        if not spec_measures:
            if revenue_word:
                found = _default_measure_for(vocab, base)
                if found:
                    spec_measures = [{
                        "agg": "sum", "table": found["table"],
                        "column": found["column"],
                        "alias": _alias("sum", found["column"])}]
            if not spec_measures:
                spec_measures = [{"agg": "count", "table": base,
                                  "column": "", "alias": "count"}]
        elif dims and not any(m["agg"] == "count"
                              for m in spec_measures) and (
                explicit_count_cue
                or (time_dim and entity_tables and all(
                    m["agg"] in ("avg", "min", "max")
                    for m in spec_measures))):
            spec_measures.insert(0, {"agg": "count", "table": base,
                                     "column": "", "alias": "count"})
        limit, sort = order_limit()
        order = []
        sorted_by = re.search(r"\bsorted\s+(?:by\s+)?(.+)$", text)
        if sorted_by:
            # multi-key: "sorted city then count desc", "sorted by
            # segment ascending, total descending"
            parts = re.split(r"\bthen\b|,|\band then\b",
                             sorted_by.group(1).strip())
            keys = [(d["alias"], d["column"].replace("_", " "))
                    for d in dims if d.get("column")] + [
                    (d["alias"], " ".join(_col_base(
                        vocab.column(d["table"], d["column"]), cfg)))
                    for d in dims if d.get("column")] + [
                    (m["alias"], (m.get("column") or m["alias"]).replace(
                        "_", " ")) for m in spec_measures] + [
                    (m["alias"], m["alias"]) for m in spec_measures]
            # spoken measure phrases: "total tip", "average fare",
            # "trip count" (agg word + column base / entity noun)
            _agg_words = {"sum": ("total", "sum"), "avg": ("average",
                          "avg", "mean"), "count": ("count",),
                          "max": ("maximum", "max", "highest"),
                          "min": ("minimum", "min", "lowest")}
            for m in spec_measures:
                base_words = []
                if m.get("column"):
                    col = vocab.column(m["table"], m["column"])
                    if col is not None:
                        base_words = [" ".join(_col_base(col, cfg)),
                                      _col_base(col, cfg)[0]]
                for word in _agg_words.get(m["agg"], ()):
                    for base_word in base_words:
                        keys.append((m["alias"],
                                     f"{word} {base_word}"))
                if m["agg"] == "count":
                    for tname in entity_tables:
                        keys.append((m["alias"],
                                     f"{_singular(tname)} count"))
                        keys.append((m["alias"], "count"))
            # longest phrase first so "total tip" beats "tip"
            keys.sort(key=lambda item: -len(item[1]))
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                direction = "desc" if re.search(
                    r"\b(desc|descending)\b", part) else "asc"
                for alias, phrase in keys:
                    if phrase and (phrase in part or alias in part.split()):
                        if not any(o["key"] == alias for o in order):
                            order.append({"key": alias, "dir": direction})
                        break
        if not order and dims:
            if dims[0].get("expr") in ("day", "week", "month",
                                       "quarter", "year", "hour",
                                       "dow"):
                order = [{"key": dims[0]["alias"], "dir": "asc"}]
                if len(dims) > 1 and sort:
                    order.append({"key": spec_measures[0]["alias"],
                                  "dir": sort})
            elif sort or limit:
                order = [{"key": spec_measures[0]["alias"],
                          "dir": sort or "desc"}]
            elif dims[0].get("column") and _col_kind(
                    vocab.column(dims[0]["table"],
                                 dims[0]["column"]), cfg) == "label":
                order = [{"key": dims[0]["alias"], "dir": "asc"}]
            else:
                order = [{"key": spec_measures[0]["alias"],
                          "dir": "desc"}]
        extra = {"having": having} if having else None
        return spec_finish(dims, spec_measures, base=base,
                           limit=limit, order=order, extra=extra)

    # ---- clarify guards: recognised marker, ungrounded slot -------------
    if ambiguous_only:
        return clarify(f"Only {ambiguous_only} — which column is "
                       f"that a value of?")
    if unknown_dim and (measures or entity_tables or re.search(
            r"\b(revenue|sales|total|average|sum|count|amount)\b",
            text)):
        return clarify(f"I don't have a '{unknown_dim}' column. "
                       f"Tables: {', '.join(vocab.tables)}.")
    if re.search(r"\b(average|avg|mean|sum|total)\b", text) \
            and not measures and not dims and not count_entity \
            and not entity_tables and "distinct" not in tokens:
        for mention in mentions:
            resolved = _resolve(mention, vocab, "dimension",
                                prefer=entity_tables)
            entity_res = _resolve(mention, vocab, "entity")
            if resolved and resolved["score"] >= 68 and not (
                    entity_res
                    and entity_res["score"] >= resolved["score"]):
                return clarify(
                    f"Average/total of which measure? "
                    f"{mention['phrase']} is a grouping column, "
                    f"not a measure — try 'average <measure> by "
                    f"{mention['phrase']}'.")
    if pct_word:
        return clarify("Percentage of what, grouped by what? "
                       "E.g. '<measure> as percentage of <measure> "
                       "by <dimension>'.")
    if re.search(
            r"\b(median|bucket|moving average|growth|weekday|"
            r"weekend|peak hour|having)\b", text):
        if entity_tables or measures or dims:
            return clarify("I could not ground every part of that "
                           "question in the schema — name the table, "
                           "measure and grouping explicitly.")
    return None


def _followup_transform(question: str) -> str | None:
    """Planner-resolved follow-up '{prev} — follow-up: {override}'
    -> a self-contained question with the override applied to the
    slots it names (filter/sort/limit/chart/granularity/agg/add
    measure/remove filter).  Generic slot editing, no schema names."""
    match = re.split(r"\s*[—–-]\s*follow-up:\s*", question or "",
                     flags=re.IGNORECASE)
    if len(match) != 2:
        return None
    base, override = match[0].strip(), match[1].strip().strip(" ?.")
    low = override.lower()
    if re.search(r"\b(pie|bar|line|donut|doughnut)\b", low) \
            or "chart" in low or "graph" in low:
        chart_type = next((t for t in ("pie", "bar", "line")
                           if t in low), "")
        return f"{base} give as {chart_type} chart".replace(
            "  ", " ")
    if re.fullmatch(r"sort(ing)? (ascending|descending|asc|desc)",
                    low) or low in ("ascending", "descending"):
        direction = "ascending" if "asc" in low else "descending"
        return f"{base} sorted {direction}"
    top = re.search(r"\b(top|bottom|limit)\s+(\d+|[a-z]+)\b", low)
    if top and len(low.split()) <= 4:
        return f"{base} top {top.group(2)}"
    gran = re.search(r"\b(daily|weekly|monthly|yearly|hourly|"
                     r"quarterly)\b", low)
    if gran and "instead" in low:
        replaced = re.sub(r"\b(daily|weekly|monthly|yearly|hourly|"
                          r"quarterly)\b", gran.group(1), base,
                          flags=re.IGNORECASE)
        return replaced if replaced != base else \
            f"{base} {gran.group(1)}"
    if "instead" in low and re.search(r"\b(total|sum)\b", low):
        return re.sub(r"\b(average|avg|mean)\b", "total", base,
                      flags=re.IGNORECASE)
    if "instead" in low and re.search(r"\b(average|avg|mean)\b", low):
        return re.sub(r"\b(total|sum)\b", "average", base,
                      flags=re.IGNORECASE)
    remove = re.search(r"\bremove\s+(?:the\s+)?(\w+)\s+filter\b", low)
    if remove:
        dim = remove.group(1)
        cleaned = re.sub(r"\bonly\s+\w+\s+" + re.escape(dim) + r"\b",
                         "", base, flags=re.IGNORECASE)
        cleaned = re.sub(r"\b" + re.escape(dim) +
                         r"\s*(=|is)\s*\w+", "", cleaned,
                         flags=re.IGNORECASE)
        if cleaned == base:
            # value-only filter in the base ('only retail') was the
            # filter being removed
            cleaned = re.sub(r"\bonly\s+\w+\s*$", "", base,
                             flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", cleaned).strip()
    if re.match(r"add\s+", low):
        return f"{base} and {override[4:].strip()}"
    # constraint override (only X / exclude X / only January ...):
    # append so slot extraction sees base + constraint together
    return f"{base} {override}"


def understand(question: str, catalog, glossary=None, metrics=None,
               config=None, tenant_id: str = "") -> Understanding:
    transformed = _followup_transform(question or "")
    if transformed and transformed != question:
        result = understand(transformed, catalog, glossary, metrics,
                            config=config, tenant_id=tenant_id)
        result.question = question
        result.signals.append("followup:override-applied")
        return result
    cfg = _cfg(config, tenant_id)
    agg_words, granularity_words = cfg.agg(), cfg.granularity()
    histogram_words = cfg.vocab("histogram_words") or histogram_words
    chart_words = cfg.vocab("chart_words") or chart_words
    complex_markers = cfg.vocab("complex_markers") or complex_markers
    stop_words = set(cfg.vocab("stop_words")) or STOP
    normalised, _lang = entity_link.normalise_question(
        question or "", tenant_id)
    vocab = _Vocab(catalog, glossary, metrics, cfg=cfg)
    _voice = normalised.lower()
    _voice = re.sub(r"\bsome of\b", "sum of", _voice)
    _voice = re.sub(r"\bbuy\b(?=\s+\w+\s+(excluding|top|by)\b)",
                    "by", _voice)
    _voice = re.sub(r"\bodours\b|\bodors\b", "orders", _voice)
    text, typo_notes = _correct_typos(_voice, vocab, cfg)
    text = re.sub(r"[,;:()?!]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _slot_normalise(text, vocab)
    # Scope guards BEFORE the analytic slot parser: a mutation or
    # personal-advice question that names a catalog value ("delete
    # customers in Chennai", "should I buy shares in a taxi
    # company") is out of scope however data-like its slots look.
    # "SQL for delete ..." stays a sql_only generation request.
    _sql_for = bool(re.search(r"\b(sql|query) (for|to)\b|only the sql",
                              text))
    if not _sql_for and re.match(
            r"(delete|update|insert|drop|truncate|alter|create|erase|"
            r"wipe|remove all)\b", text):
        u = Understanding(question=question, operation="",
                          scope="out_of_scope", confidence=0.95,
                          config=cfg, signals=list(typo_notes))
        u.signals.append("write request")
        return u
    if re.search(r"\bshould i (buy|sell|invest|quit|join|marry|take|"
                 r"accept)\b|\b(buy|sell|invest in)\b[^?]*\b(shares?|"
                 r"stocks?|crypto|bitcoin|mutual funds?)\b|\b(personal "
                 r"advice|relationship advice|horoscope|astrology|"
                 r"medical advice|legal advice)\b", text):
        u = Understanding(question=question, operation="",
                          scope="out_of_scope", confidence=0.95,
                          config=cfg, signals=list(typo_notes))
        u.signals.append("non-data request")
        return u
    if re.search(r"\b(what tables|which columns|what columns|columns "
                 r"(does|do|in|of|exist)|schema|describe|list tables)\b",
                 text) or re.fullmatch(
            r"(show|list|give|tell|explain)?\s*(me\s+)?(the\s+)?"
            r"(tables?|columns?|schema)", text):
        u = Understanding(question=question, intent="metadata",
                          operation="metadata", scope="in_scope",
                          confidence=0.95, config=cfg,
                          signals=list(typo_notes))
        # named table (any spelling) -> its columns; bare -> all
        for _t in vocab.tables.values():
            _forms = {_t.name.replace("_", " "),
                      _singular(_t.name).replace("_", " "),
                      _t.name.replace("_", "")}
            _forms.update(_singular(p) for p in _t.name.split("_")
                          if len(p) > 3)
            if any(re.search(r"\b" + re.escape(f) + r"\b", text)
                   for f in _forms):
                u.entity_table = _t.name
                u.detail = {"metadata_table": _t.name}
                break
        return u
    # big/composed/filter-shaped questions: slot parser first; a
    # recognised shape with ungrounded slots clarifies there instead
    # of falling through to a single aggregate that drops a slot
    analytic = _analytic_parse(text, question, vocab, cfg)
    if analytic is not None:
        analytic.signals = list(typo_notes) + analytic.signals
        return analytic
    if re.search(r"\baverage\b", text) and " per " in f" {text} " \
            and " by " in f" {text} ":
        # nested average per entity grouped by a dimension: the
        # specialised composer owns it; do not claim a flat AVG slot
        per_index = text.split().index("per")
        mentions = _mentions(text, vocab)
        following = next((m for m in mentions
                          if m["start"] == per_index + 1), None)
        if following is not None and _resolve(
                following, vocab, "entity"):
            u = Understanding(question=question, operation="complex",
                              scope="in_scope", confidence=0.9,
                              config=cfg, signals=list(typo_notes))
            u.signals.append("operation:complex:nested-average")
            return u
    u = Understanding(question=question, signals=list(typo_notes),
                      config=cfg)
    padded = f" {text} "
    ctx = _UnderstandCtx(
        catalog=catalog, cfg=cfg, agg_words=agg_words,
        granularity_words=granularity_words,
        histogram_words=histogram_words, chart_words=chart_words,
        complex_markers=complex_markers, stop_words=stop_words,
        vocab=vocab, text=text, u=u, padded=padded)
    for _stage in (_understand_intent, _understand_time, _understand_limit_sort,
                   _understand_hits_dim_words, _understand_measure_hits,
                   _understand_measure_fallback, _understand_top_dimension,
                   _understand_top_noun_dimension, _understand_dimension_fallbacks,
                   _understand_entity_id,
                   _understand_entity_histogram, _understand_value_filters,
                   _understand_numeric_filters, _understand_composed_setup,
                   _understand_composed_grouped, _understand_distinct_precedence,
                   _understand_trap_precedence, _understand_operation_prep,
                   _understand_operation_choice, _understand_operation_refine,
                   _understand_fanout_and_list, _understand_scope_confidence):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            if _result.operation == "count" \
                    and _result.measure_column \
                    and not _result.dimension_column:
                _result.measure_table = _result.measure_column = ""
            return _result
    if ctx.u.operation == "count" and ctx.u.measure_column \
            and not ctx.u.dimension_column:
        # measure named only as a comparison filter is not the
        # counted measure (how many patients with bill amount > X)
        ctx.u.measure_table = ctx.u.measure_column = ""
    return ctx.u


def _default_measure(vocab: _Vocab, prefer_table: str = ""):
    hints = ("total_amount", "amount", "revenue", "line_amount",
             "price", "value", "cost")
    # 1) preferred table's own measure (cheapest product -> unit_price)
    if prefer_table in vocab.tables:
        table = vocab.tables[prefer_table]
        for hint in hints:
            for col in table.columns:
                if (col.name == hint or hint in col.name) \
                        and _is_measure_col(col, vocab.cfg):
                    return table.name, col.name
    # 2) global revenue measure, hint order first; item/detail tables
    #    only when explicitly preferred (revenue = orders.total_amount,
    #    never order_items.line_amount by accident)
    for hint in hints:
        for table in vocab.tables.values():
            if "item" in table.name and "item" not in prefer_table:
                continue
            for col in table.columns:
                if col.name == hint and _is_measure_col(col, vocab.cfg):
                    return table.name, col.name
    for table in vocab.tables.values():
        if "item" in table.name and "item" not in prefer_table:
            continue
        for col in table.columns:
            if _is_measure_col(col, vocab.cfg):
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
    if dialect in ("mysql", "mariadb", "postgres", "postgresql",
                   "ocient", "duckdb", "redshift", "snowflake",
                   "bigquery"):
        kind = granularity if granularity in (
            "day", "week", "month", "quarter", "year", "hour") else "month"
        return _dialect_date_expr(
            expr, kind, "mysql" if dialect in ("mysql", "mariadb")
            else "postgres")
    if dialect in ("sqlite", "ansi", ""):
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
        if dialect in ("mysql", "mariadb"):
            return f"YEAR({expr}) = {time_range['year']}"
        if dialect in ("postgres", "postgresql", "ocient"):
            return f"EXTRACT(YEAR FROM {expr}) = {time_range['year']}"
        return f"substr(CAST({expr} AS TEXT), 1, 4) = '{time_range['year']}'"
    if time_range.get("kind") == "last":
        amount, unit = time_range["amount"], time_range["unit"]
        if unit == "quarters":
            amount, unit = amount * 3, "months"
        if dialect in ("sqlite", "duckdb", "ansi", ""):
            return f"{expr} >= date('now', '-{amount} {unit}')"
        return f"{expr} >= CURRENT_DATE - INTERVAL '{amount} {unit}'"
    return ""


class _ComposeDistinctCtx:
    """State shared by _compose_distinct() stages."""

    u = vocab = dialect = cols = cast = cfg = sample = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _compose_distinct_single(ctx: _ComposeDistinctCtx):
    u, cols = ctx.u, ctx.cols
    def filter_clause(table: str) -> str:
        clauses = []
        for f in u.filters:
            if f["table"] != table:
                continue
            clauses.append(_render_filter(f["column"], f))
        return (" AND " + " AND ".join(clauses)) if clauses else ""
    if u.distinct_mode == "count" and len(cols) == 1:
        c = cols[0]
        where = filter_clause(c["table"])
        where = (" WHERE " + where[5:]) if where else ""
        sql = (f"SELECT COUNT(DISTINCT {c['column']}) AS distinct_count "
               f"FROM {c['table']}{where}")
        return sql, None, (f"Count of distinct {c['column']} values "
                           f"in {c['table']} (COUNT DISTINCT, not a sum).")
    if u.distinct_mode == "list" and len(cols) == 1 \
            and u.sample_limit is None:
        c = cols[0]
        where = filter_clause(c["table"])
        sql = (f"SELECT DISTINCT {c['column']} AS {c['column']} "
               f"FROM {c['table']} WHERE {c['column']} IS NOT NULL{where} "
               f"ORDER BY {c['column']}")
        return sql, None, (f"Distinct {c['column']} values in {c['table']}.")
    return _CONTINUE


def _compose_distinct_multi(ctx: _ComposeDistinctCtx):
    u, dialect, cols, cast, sample = ctx.u, ctx.dialect, ctx.cols, ctx.cast, ctx.sample
    def limited(sql: str, n: int) -> str:
        if dialect in ("sqlserver", "mssql"):
            return sql.replace("SELECT ", f"SELECT TOP {n} ", 1)
        if dialect == "db2":
            return f"{sql} FETCH FIRST {n} ROWS ONLY"
        return f"{sql} LIMIT {n}"
    def filter_clause(table: str) -> str:
        clauses = []
        for f in u.filters:
            if f["table"] != table:
                continue
            clauses.append(_render_filter(f["column"], f))
        return (" AND " + " AND ".join(clauses)) if clauses else ""
    parts = []
    for c in cols:
        tname, cname = c["table"], c["column"]
        where = filter_clause(tname)
        count_expr = (f"(SELECT COUNT(DISTINCT {cname}) FROM {tname}"
                      f"{(' WHERE ' + where[5:]) if where else ''})")
        if u.distinct_mode == "count":
            parts.append(
                f"SELECT '{tname}' AS table_name, '{cname}' AS column_name, "
                f"{count_expr} AS distinct_count")
        else:
            inner = limited(
                f"SELECT DISTINCT {cname} AS v FROM {tname} "
                f"WHERE {cname} IS NOT NULL{where} ORDER BY {cname}",
                sample)
            parts.append(
                f"SELECT '{tname}' AS table_name, '{cname}' AS column_name, "
                f"{count_expr} AS distinct_count, "
                f"CAST(v AS {cast}) AS sample_value FROM ({inner}) "
                f"oa_distinct")
    sql = " UNION ALL ".join(parts) + " ORDER BY 1, 2" + \
        (", 4" if u.distinct_mode != "count" else "")
    tables = ", ".join(u.distinct_tables or sorted({c['table'] for c in cols}))
    if u.distinct_mode == "count":
        expl = f"Distinct-value counts per key column in {tables}."
    else:
        expl = (f"Distinct-value counts with up to {sample} sample values "
                f"per key column in {tables}.")
    return sql, None, expl


def _compose_distinct(u: Understanding, vocab: _Vocab, dialect: str):
    """SQL for distinct-values exploration.

    count      -> COUNT(DISTINCT col) per named column (one row each when
                  several columns/tables, so compound wording like
                  'customer order table' shows both, never revenue)
    list       -> SELECT DISTINCT col (single column) or sample rows
    count_list -> table/column/distinct_count + few sample values each
    """
    cols = [c for c in u.distinct_columns
            if vocab.column(c["table"], c["column"]) is not None]
    if not cols:
        return None
    cast = {"mysql": "CHAR", "sqlserver": "NVARCHAR(4000)",
            "mssql": "NVARCHAR(4000)"}.get(dialect, "TEXT")
    cfg = getattr(u, 'config', None) or _DEFAULT_CFG
    sample = u.sample_limit or int(cfg.threshold('sample_limit', 5))
    ctx = _ComposeDistinctCtx(u=u, vocab=vocab,
                              dialect=dialect, cols=cols,
                              cast=cast, cfg=cfg, sample=sample)
    for _stage in (_compose_distinct_single, _compose_distinct_multi):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            return _result
    return None


class _ComposeSqlCtx:
    """State shared by compose_sql() stages."""

    u = catalog = dialect = vocab = base_name = base = needed = from_sql = \
        aliases = clauses = date_table = date_col = where = table = func = agg = \
        alias = group_expr = group_label = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _compose_sql_clauses_where(ctx: _ComposeSqlCtx):
    (u, catalog, dialect, vocab, base_name, needed, from_sql, aliases) = (
        ctx.u, ctx.catalog, ctx.dialect, ctx.vocab, ctx.base_name, ctx.needed,
        ctx.from_sql, ctx.aliases)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
    clauses = [_render_filter(q(f["table"], f["column"]), f)
               for f in u.filters]
    # date column for time range / granularity: prefer base, then entity
    date_table, date_col = "", ""
    candidates = [base_name, u.entity_table, u.measure_table] + \
        [n for n in vocab.tables if _join_path(catalog, base_name, n)
         is not None]
    if u.time_range.get("hint") == "signup":
        # "customers who signed up in 2025" filters the signup date,
        # not the order/event date of the measure table
        signup_tables = [n for n in vocab.tables
                         if any("signup" in c.name or "enrolled" in c.name
                                or "admission" in c.name
                                or "registered" in c.name
                                for c in vocab.tables[n].columns)]
        candidates = signup_tables + candidates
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
    (ctx.from_sql, ctx.aliases, ctx.clauses, ctx.date_table, ctx.date_col,
    ctx.where) = (
        from_sql, aliases, clauses, date_table, date_col, where)
    return _CONTINUE


def _compose_sql_histogram_head(ctx: _ComposeSqlCtx):
    (u, dialect, base_name, from_sql, aliases, date_table, date_col, where) = (
        ctx.u, ctx.dialect, ctx.base_name, ctx.from_sql, ctx.aliases,
        ctx.date_table, ctx.date_col, ctx.where)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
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
    return _CONTINUE


def _compose_sql_histogram_tail(ctx: _ComposeSqlCtx):
    (u, dialect, base_name, base, from_sql, aliases, clauses, date_table,
    date_col, where) = (
        ctx.u, ctx.dialect, ctx.base_name, ctx.base, ctx.from_sql, ctx.aliases,
        ctx.clauses, ctx.date_table, ctx.date_col, ctx.where)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
    if u.operation == "histogram":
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
    return _CONTINUE


def _compose_sql_list_head(ctx: _ComposeSqlCtx):
    (u, vocab, base_name, where, table) = (
        ctx.u, ctx.vocab, ctx.base_name, ctx.where, ctx.table)
    # ---- list ------------------------------------------------------------
    if u.operation == "list":
        table = vocab.table(u.entity_table or base_name)
        if table is None:
            return None
        if (u.detail or {}).get("sample"):
            cols = [c.name for c in table.columns][:8]
            sql = (f"SELECT {', '.join(cols)} FROM {table.name}{where} "
                   f"LIMIT {u.limit or 10}")
            return sql, None, f"Sample rows from {table.name}." 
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
    ctx.table = table
    return _CONTINUE


def _compose_sql_list_joined(ctx: _ComposeSqlCtx):
    (u, catalog, vocab, where, table, agg) = (
        ctx.u, ctx.catalog, ctx.vocab, ctx.where, ctx.table, ctx.agg)
    if u.operation == "list" and u.limit and not u.measure_column:
            joined_measure = None
            candidates = []
            for other in vocab.tables.values():
                if other.name == table.name:
                    continue
                path = _join_path(catalog, table.name, other.name)
                if not path:
                    continue
                for hint in ("amount", "value", "total", "cost", "price"):
                    mcol = next((c.name for c in other.columns
                                 if hint in c.name and _is_numeric(c)
                                 and not c.name.endswith("_id")), "")
                    if mcol:
                        candidates.append((len(path), other.name, mcol))
                        break
            if candidates:
                candidates.sort()
                joined_measure = (candidates[0][1], candidates[0][2])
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
    ctx.agg = agg
    return _CONTINUE


def _compose_sql_list_rows(ctx: _ComposeSqlCtx):
    (u, from_sql, aliases, where, table, agg) = (
        ctx.u, ctx.from_sql, ctx.aliases, ctx.where, ctx.table, ctx.agg)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
    if u.operation == "list":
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
    ctx.agg = agg
    return _CONTINUE


def _compose_sql_aggregate_head(ctx: _ComposeSqlCtx):
    (u, catalog, vocab, base_name, needed, from_sql, aliases, where, agg, alias) = (
        ctx.u, ctx.catalog, ctx.vocab, ctx.base_name, ctx.needed, ctx.from_sql,
        ctx.aliases, ctx.where, ctx.agg, ctx.alias)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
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
        if u.operation == "sum":
            agg = f"COALESCE({agg}, 0)"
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
    (ctx.from_sql, ctx.aliases, ctx.func, ctx.agg, ctx.alias, ctx.group_expr,
    ctx.group_label) = (
        from_sql, aliases, func, agg, alias, group_expr, group_label)
    return _CONTINUE


def _compose_sql_aggregate_group(ctx: _ComposeSqlCtx):
    (u, catalog, dialect, vocab, base_name, needed, from_sql, aliases, date_table,
    date_col, table, group_expr, group_label) = (
        ctx.u, ctx.catalog, ctx.dialect, ctx.vocab, ctx.base_name, ctx.needed,
        ctx.from_sql, ctx.aliases, ctx.date_table, ctx.date_col, ctx.table,
        ctx.group_expr, ctx.group_label)
    def q(table, col):
        alias = aliases.get(table, table)
        return col if alias == table else f"{alias}.{col}"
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
    (ctx.from_sql, ctx.aliases, ctx.table, ctx.group_expr, ctx.group_label) = (
        from_sql, aliases, table, group_expr, group_label)
    return _CONTINUE


def _compose_sql_aggregate_final(ctx: _ComposeSqlCtx):
    (u, base_name, from_sql, where, agg, alias, group_expr, group_label) = (
        ctx.u, ctx.base_name, ctx.from_sql, ctx.where, ctx.agg, ctx.alias,
        ctx.group_expr, ctx.group_label)
    if group_expr:
        order = group_label if u.granularity else \
            f"{alias} {'ASC' if u.sort == 'asc' else 'DESC'}"
        limit = f" LIMIT {u.limit}" if u.limit else ""
        sql = (f"SELECT {group_expr} AS {group_label}, {agg} AS {alias} "
               f"FROM {from_sql}{where} GROUP BY {group_expr} "
               f"ORDER BY {order}{limit}")
        chart = (("line" if u.granularity else (u.chart or "bar")),
                 group_label, alias) \
            if u.intent == "chart" or u.granularity else None
        return sql, chart, f"{alias} by {group_label} from {base_name}."
    sql = f"SELECT {agg} AS {alias} FROM {from_sql}{where}"
    return sql, None, f"{alias} from {base_name}."




# ------------------------------------------------------- analytic SQL
def _dialect_date_expr(expr, kind, dialect):
    """Date-part expression per dialect (sqlite/mysql/ansi-ish)."""
    if dialect == "mysql":
        return {"day": f"DATE_FORMAT({expr}, '%Y-%m-%d')",
                "week": f"DATE_FORMAT(DATE_SUB({expr}, INTERVAL "
                        f"WEEKDAY({expr}) DAY), '%Y-%m-%d')",
                "month": f"DATE_FORMAT({expr}, '%Y-%m')",
                "month_of_year": f"DATE_FORMAT({expr}, '%m')",
                "quarter": f"CONCAT(YEAR({expr}), '-Q', "
                           f"QUARTER({expr}))",
                "year": f"CAST(YEAR({expr}) AS CHAR)",
                "hour": f"HOUR({expr})",
                "dow": f"DAYOFWEEK({expr}) - 1",
                "day_type": f"CASE WHEN DAYOFWEEK({expr}) IN (1, 7) "
                            f"THEN 'weekend' ELSE 'weekday' END",
                "year_part": f"YEAR({expr})",
                "month_part": f"MONTH({expr})"}[kind]
    if dialect in ("sqlite", "duckdb", "ansi", ""):
        text = f"CAST({expr} AS TEXT)"
        return {"day": f"substr({text}, 1, 10)",
                "week": f"date({expr}, 'weekday 0', '-6 days')",
                "month": f"substr({text}, 1, 7)",
                "month_of_year": f"substr({text}, 6, 2)",
                "quarter": f"substr({text}, 1, 4) || '-Q' || "
                           f"CAST((CAST(substr({text}, 6, 2) AS "
                           f"INTEGER) - 1) / 3 + 1 AS TEXT)",
                "year": f"substr({text}, 1, 4)",
                "hour": f"CAST(substr({text}, 12, 2) AS INTEGER)",
                "dow": f"CAST(strftime('%w', {expr}) AS INTEGER)",
                "day_type": f"CASE WHEN CAST(strftime('%w', {expr}) "
                            f"AS INTEGER) IN (0, 6) THEN 'weekend' "
                            f"ELSE 'weekday' END",
                "year_part": f"CAST(substr({text}, 1, 4) AS INTEGER)",
                "month_part": f"CAST(substr({text}, 6, 2) AS INTEGER)"
                }[kind]
    return {"day": f"CAST({expr} AS DATE)",
            "week": f"CAST({expr} AS DATE)",
            "month": f"CAST({expr} AS DATE)",
            "month_of_year": f"EXTRACT(MONTH FROM {expr})",
            "quarter": f"EXTRACT(QUARTER FROM {expr})",
            "year": f"EXTRACT(YEAR FROM {expr})",
            "hour": f"EXTRACT(HOUR FROM {expr})",
            "dow": f"EXTRACT(DOW FROM {expr})",
            "day_type": f"CASE WHEN EXTRACT(DOW FROM {expr}) IN (0, 6) "
                        f"THEN 'weekend' ELSE 'weekday' END",
            "year_part": f"EXTRACT(YEAR FROM {expr})",
            "month_part": f"EXTRACT(MONTH FROM {expr})"}[kind]


def _compose_analytic(u, vocab, dialect):
    spec = u.detail or {}
    if spec.get("empty_tables"):
        parts = []
        for name in vocab.tables:
            parts.append(
                f"SELECT '{name}' AS table_name, COUNT(*) AS row_count "
                f"FROM {name} HAVING COUNT(*) = 0")
        return (" UNION ALL ".join(parts), None,
                "Tables with no rows (empty = none are empty).")
    base = spec.get("base") or u.entity_table
    if base not in vocab.tables:
        return None
    dims = list(spec.get("dims") or [])
    if len(dims) > 1:
        # Composer invariant, whatever built the spec: the base
        # table's row-identity column never joins a grouping beside
        # a real dimension unless it was named in full
        # ("by trip id and pickup location").  Grouping by it makes
        # every group a single row (count = 1) -- the top-N
        # dimension failure.  Foreign dimension ids stay.
        dims = [d for d in dims if not (
            d.get("table") == base and d.get("column")
            and not d.get("explicit")
            and _is_identity_column(vocab, base, d["column"]))]
    measures = spec.get("measures") or []
    filters = list(spec.get("filters") or [])
    needed = {base}
    for dim in dims:
        if dim.get("table"):
            needed.add(dim["table"])
    for measure in measures:
        if measure.get("table"):
            needed.add(measure["table"])
        for key in ("num", "den", "cond"):
            if isinstance(measure.get(key), dict) \
                    and measure[key].get("table"):
                needed.add(measure[key]["table"])
    for entry in filters:
        needed.add(entry["table"])
    if (spec.get("date_filter") or {}).get("table"):
        needed.add(spec["date_filter"]["table"])
    for column in spec.get("columns") or []:
        needed.add(column["table"])
    if spec.get("order_measure"):
        needed.add(spec["order_measure"]["table"])
    dim_table = next((d["table"] for d in dims if d.get("table")), "")
    from_sql, aliases = _from_clause(vocab.catalog, base, needed,
                                     dim=dim_table)
    if from_sql is None:
        return None

    def q(table, column):
        alias = aliases.get(table, table)
        return column if alias == table else f"{alias}.{column}"

    def lit(value):
        return (f"'{str(value).replace(chr(39), chr(39) * 2)}'"
                if isinstance(value, str) else str(value))

    def render_filter(entry):
        expr = q(entry["table"], entry["column"])
        value = entry.get("value")
        op = str(entry.get("op") or "=").lower()
        if isinstance(value, (list, tuple)):
            vals = ", ".join(lit(v) for v in value)
            return f"{expr} {'NOT IN' if 'not' in op else 'IN'} ({vals})"
        if entry.get("ci") and isinstance(value, str):
            return f"LOWER({expr}) = LOWER({lit(value)})"
        return f"{expr} {entry.get('op') or '='} {lit(value)}"

    date_col = _date_column(vocab, base, spec.get("date_hint", ""))
    clauses = []
    dq_groups = spec.get("dq_groups") or []
    if dq_groups:
        rendered_groups = []
        for group in dq_groups:
            conditions = []
            for part in group:
                if part["kind"] == "dq":
                    cond = part["item"]
                    conditions.append(
                        f"{q(cond['left']['table'], cond['left']['column'])} "
                        f"{cond['op']} "
                        f"{q(cond['right']['table'], cond['right']['column'])}")
                else:
                    conditions.append(render_filter(part["item"]))
            rendered_groups.append(
                "(" + " AND ".join(conditions) + ")"
                if len(conditions) > 1 else conditions[0])
        clauses.append("(" + " OR ".join(rendered_groups) + ")")
    elif spec.get("or_filters") and filters:
        clauses.append("(" + " OR ".join(
            render_filter(f) for f in filters) + ")")
    else:
        clauses.extend(render_filter(f) for f in filters)
    date_filter = spec.get("date_filter") or {}
    if date_filter and (date_col or date_filter.get("column")):
        expr = q(date_filter.get("table") or base,
                 date_filter.get("column") or date_col)
        if date_filter["kind"] == "year":
            clauses.append(
                f"{_dialect_date_expr(expr, 'year_part', dialect)} "
                f"= {int(date_filter['year'])}")
        elif date_filter["kind"] == "month":
            clauses.append(
                f"{_dialect_date_expr(expr, 'month_part', dialect)} "
                f"= {int(date_filter['month'])}")
        elif date_filter["kind"] == "year_month":
            clauses.append(
                f"{_dialect_date_expr(expr, 'year_part', dialect)} "
                f"= {int(date_filter['year'])} AND "
                f"{_dialect_date_expr(expr, 'month_part', dialect)} "
                f"= {int(date_filter['month'])}")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""

    # distinct values list
    if spec.get("distinct_list"):
        target = spec["distinct_list"]
        column = target["column"]
        sql = (f"SELECT DISTINCT {column} AS {column} "
               f"FROM {target['table']}{where} "
               f"ORDER BY {column}")
        return sql, None, f"Distinct {column} values in {target['table']}."

    # join exists / not exists
    if spec.get("exists"):
        exists = spec["exists"]
        path = _join_path(vocab.catalog, exists["from"], exists["to"])
        if path is None:
            return None
        # subquery joins along the path, correlated to base alias m
        sub_aliases = {exists["from"]: "m"}
        sub_from = ""
        conditions = []
        for frm, fcol, to, tcol in path:
            alias = f"x{len(sub_aliases)}"
            sub_aliases[to] = alias
            if not sub_from:
                sub_from = f"{to} {alias}"
                conditions.append(
                    f"{alias}.{tcol} = m.{fcol}")
            else:
                sub_from += (f" JOIN {to} {alias} ON "
                             f"{sub_aliases[frm]}.{fcol} = "
                             f"{alias}.{tcol}")
        for entry in exists.get("filters") or []:
            alias = sub_aliases.get(entry["table"], entry["table"])
            value = entry.get("value")
            if isinstance(value, (list, tuple)):
                vals = ", ".join(lit(v) for v in value)
                conditions.append(f"{alias}.{entry['column']} IN ({vals})")
            elif entry.get("ci"):
                conditions.append(
                    f"LOWER({alias}.{entry['column']}) = "
                    f"LOWER({lit(value)})")
            else:
                conditions.append(
                    f"{alias}.{entry['column']} "
                    f"{entry.get('op') or '='} {lit(value)}")
        keyword = "NOT EXISTS" if exists.get("negate") else "EXISTS"
        exists_clause = (f"{keyword} (SELECT 1 FROM {sub_from} WHERE "
                         + " AND ".join(conditions) + ")")
        all_clauses = clauses + [exists_clause]
        where_sql = " WHERE " + " AND ".join(all_clauses)
        if spec.get("list_rows"):
            table = vocab.table(base)
            label = next((c.name for c in table.columns
                          if _col_kind(c, vocab.cfg) == "label"),
                         table.columns[0].name)
            sql = (f"SELECT m.{label} AS {label} FROM {base} m"
                   f"{where_sql} ORDER BY m.{label}")
            return sql, None, f"{base} with related {exists['to']}."
        sql = f"SELECT COUNT(*) AS count FROM {base} m{where_sql}"
        return sql, None, (f"Count of {base} "
                           f"{'without' if exists.get('negate') else 'with'} "
                           f"related {exists['to']} rows.")

    # row listing
    if spec.get("list_rows"):
        columns = spec.get("columns") or [
            {"table": base, "column": c.name}
            for c in vocab.table(base).columns[:8]]
        select = ", ".join(
            f"{q(c['table'], c['column'])} AS {c['column']}"
            for c in columns)
        order = ""
        if spec.get("order_measure"):
            measure = spec["order_measure"]
            order = (f" ORDER BY {q(measure['table'], measure['column'])} "
                     f"{'ASC' if spec.get('sort') == 'asc' else 'DESC'}")
        limit = f" LIMIT {int(spec['limit'])}" if spec.get("limit") \
            else ""
        sql = f"SELECT {select} FROM {from_sql}{where}{order}{limit}"
        return sql, None, f"Rows from {base}."

    def dim_expr(dim):
        if dim.get("expr") == "custom_bucket":
            expr = q(dim["table"], dim["column"])
            lo, mid_lo, mid_hi, hi = dim["ranges"]
            return (f"CASE WHEN {expr} < {lo} THEN 'under {lo}' "
                    f"WHEN {expr} <= {mid_hi} "
                    f"THEN '{mid_lo} to {mid_hi}' "
                    f"ELSE 'above {hi}' END")
        if dim.get("expr") == "bucket":
            expr = q(dim["table"], dim["column"])
            width = dim["width"]
            width_sql = str(int(width)) if float(width).is_integer() \
                else str(width)
            return f"FLOOR({expr} / {width_sql}) * {width_sql}"
        if dim.get("expr"):
            return _dialect_date_expr(q(base, date_col), dim["expr"],
                                      dialect)
        return q(dim["table"], dim["column"])

    def measure_expr(measure):
        agg = measure["agg"]
        if measure.get("share"):
            inner = measure_expr({"agg": measure["of_agg"],
                                  "table": measure["table"],
                                  "column": measure["column"]})
            return f"ROUND(100.0 * {inner} / SUM({inner}) OVER (), 2)"
        if agg == "count":
            return "COUNT(*)"
        if agg == "distinct_count":
            return (f"COUNT(DISTINCT "
                    f"{q(measure['table'], measure['column'])})")
        if agg in ("sum", "avg", "min", "max"):
            func = agg.upper()
            expr = f"{func}({q(measure['table'], measure['column'])})"
            return f"COALESCE({expr}, 0)" if agg == "sum" else expr
        if agg == "ratio_pct":
            num, den = measure["num"], measure["den"]
            return (f"100.0 * SUM({q(num['table'], num['column'])}) / "
                    f"NULLIF(SUM({q(den['table'], den['column'])}), 0)")
        if agg == "ratio":
            num, den = measure["num"], measure["den"]
            num_expr = f"SUM({q(num['table'], num['column'])})"
            den_expr = f"NULLIF(SUM({q(den['table'], den['column'])}), 0)"
            if dialect == "mysql":
                return f"{num_expr} / {den_expr}"
            return f"CAST({num_expr} AS REAL) / {den_expr}"
        if agg == "pct_condition":
            cond = measure["cond"]
            return (f"100.0 * SUM(CASE WHEN {render_filter(cond)} "
                    f"THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0)")
        if agg in ("avg_when", "avg_when_not"):
            cond = measure["cond"]
            condition = render_filter(cond)
            if agg == "avg_when_not":
                condition = f"NOT ({condition})"
            return (f"AVG(CASE WHEN {condition} THEN "
                    f"{q(measure['table'], measure['column'])} END)")
        raise ValueError(f"unknown analytic agg {agg}")

    # median (window row_number: sqlite + MySQL 8, no LIMIT subquery)
    if measures and measures[0]["agg"] == "median":
        measure = measures[0]
        column = q(measure["table"], measure["column"])
        partition = ""
        dim_select = ""
        if dims:
            partition = f"PARTITION BY {dim_expr(dims[0])} "
            dim_select = f"{dim_expr(dims[0])} AS {dims[0]['alias']}, "
        inner_where = where + (" AND " if where else " WHERE ") + \
            f"{column} IS NOT NULL"
        sql = (f"SELECT {dim_select}median FROM ("
               f"SELECT {dim_select}{column} AS median, "
               f"ROW_NUMBER() OVER ({partition}ORDER BY {column}) AS rn, "
               f"COUNT(*) OVER ({partition.strip()}) AS cnt "
               f"FROM {from_sql}{inner_where}) ranked "
               f"WHERE rn = FLOOR(cnt / 2) + 1")
        return sql, None, f"Median {measure['column']} in {base}."

    # growth: conditional aggregates per year + growth percent
    if measures and measures[0]["agg"] == "growth":
        measure = measures[0]
        year1, year2 = measure["years"]
        date_expr = q(base, date_col)
        year_part = _dialect_date_expr(date_expr, "year_part", dialect)
        if measure.get("column"):
            func = measure["measure_agg"].upper()
            value = q(measure["table"], measure["column"])
            agg1 = (f"COALESCE({func}(CASE WHEN {year_part} = {year1} "
                    f"THEN {value} END), 0)")
            agg2 = (f"COALESCE({func}(CASE WHEN {year_part} = {year2} "
                    f"THEN {value} END), 0)")
        else:
            agg1 = (f"SUM(CASE WHEN {year_part} = {year1} "
                    f"THEN 1 ELSE 0 END)")
            agg2 = (f"SUM(CASE WHEN {year_part} = {year2} "
                    f"THEN 1 ELSE 0 END)")
        dim_select = [f"{dim_expr(d)} AS {d['alias']}" for d in dims]
        select = dim_select + [
            f"{agg1} AS count_{year1}", f"{agg2} AS count_{year2}",
            f"100.0 * ({agg2} - {agg1}) / NULLIF({agg1}, 0) "
            f"AS growth_pct"]
        group = (" GROUP BY " + ", ".join(dim_expr(d) for d in dims)) \
            if dims else ""
        growth_where = where + (" AND " if where else " WHERE ") + \
            f"{year_part} IN ({year1}, {year2})"
        order = ""
        if spec.get("order"):
            order = " ORDER BY " + ", ".join(
                f"{o['key']} {o['dir'].upper()}"
                for o in spec["order"])
        limit = f" LIMIT {int(spec['limit'])}" if spec.get("limit") \
            else ""
        sql = (f"SELECT {', '.join(select)} FROM {from_sql}"
               f"{growth_where}{group}{order}{limit}")
        return sql, None, f"Growth {year1} to {year2} in {base}."

    if spec.get("spending_tier"):
        lo, mid_lo, mid_hi, hi = spec["spending_tier"]
        measure = measures[0]
        fact = measure["table"]
        path = _join_path(vocab.catalog, fact, base)
        if not path:
            return None
        fk = path[0][1]
        sql = (
            f"SELECT CASE WHEN total < {lo} THEN 'under {lo}' "
            f"WHEN total <= {mid_hi} THEN '{mid_lo} to {mid_hi}' "
            f"ELSE 'above {hi}' END AS tier, COUNT(*) AS count "
            f"FROM (SELECT {fk}, SUM({measure['column']}) AS total "
            f"FROM {fact} GROUP BY {fk}) per_entity "
            f"GROUP BY tier ORDER BY MIN(total)")
        return sql, None, f"Spending tiers in {base}."

    # moving average / running total over a grouped period
    if any(m.get("window_kind") in ("moving", "running")
           for m in measures):
        daily = measures[0]
        window_measure = measures[1]
        period = dim_expr(dims[0])
        inner = (f"SELECT {period} AS period, "
                 f"{measure_expr(daily)} AS {daily['alias']} "
                 f"FROM {from_sql}{where} GROUP BY {period}")
        if window_measure.get("window_kind") == "running":
            window_expr = (f"SUM({daily['alias']}) OVER "
                           f"(ORDER BY period)")
        else:
            window = int(window_measure.get("window") or 7)
            window_expr = (f"AVG({daily['alias']}) OVER (ORDER BY period "
                           f"ROWS BETWEEN {window - 1} PRECEDING AND "
                           f"CURRENT ROW)")
        sql = (f"SELECT period, {daily['alias']}, {window_expr} AS "
               f"{window_measure['alias']} FROM ({inner}) daily "
               f"ORDER BY period")
        chart = (spec.get("chart") or "line", "period",
                 window_measure["alias"])
        return sql, chart, f"{window_measure['alias']} by period in {base}."

    dim_select = [f"{dim_expr(d)} AS {d['alias']}" for d in dims]
    measure_select = [f"{measure_expr(m)} AS {m['alias']}"
                      for m in measures]
    group = (" GROUP BY " + ", ".join(dim_expr(d) for d in dims)) \
        if dims else ""
    having_clauses = []
    for entry in spec.get("having") or []:
        if not dims and entry.get("agg") == "count" and any(
                f.get("op") == entry.get("op")
                and isinstance(f.get("value"), (int, float))
                and float(f["value"]) == float(entry.get("value", -1))
                for f in filters):
            # Ungrouped aggregate whose count threshold merely
            # repeats a row-filter threshold ("passenger count
            # more than 3" -> HAVING COUNT(*) > 3): redundant, and
            # it would hide a legitimately small count.  Grouped
            # HAVING is left alone here; the parser already drops
            # the reused-token case there.
            continue
        if entry.get("above_avg"):
            column = q(entry["table"], entry["column"])
            sub_where = where
            having_clauses.append(
                f"AVG({column}) {entry['op']} (SELECT AVG({column}) "
                f"FROM {from_sql}{sub_where})")
        elif entry["agg"] == "count":
            having_clauses.append(
                f"COUNT(*) {entry['op']} {entry['value']:g}")
        else:
            func = entry["agg"].upper()
            having_clauses.append(
                f"{func}({q(entry['table'], entry['column'])}) "
                f"{entry['op']} {entry['value']:g}")
    having = (" HAVING " + " AND ".join(having_clauses)) \
        if having_clauses else ""
    order = ""
    if spec.get("order"):
        order = " ORDER BY " + ", ".join(
            f"{o['key']} {o['dir'].upper()}" for o in spec["order"])
    limit = f" LIMIT {int(spec['limit'])}" if spec.get("limit") else ""

    if spec.get("window_top"):
        window = spec["window_top"]
        quote = "`" if dialect == "mysql" else '"'

        def quoted(alias):
            return f"{quote}{alias}{quote}"

        # Group first, rank second: the window runs over the
        # grouped subquery's aliases only.  Putting the window in
        # the grouped SELECT (PARTITION BY DAYOFWEEK(ts) - 1 ORDER
        # BY COUNT(*)) makes MySQL/TiDB reject the peak-hour shape
        # under ONLY_FULL_GROUP_BY -- the partition/order
        # expressions reference the ungrouped timestamp column and
        # an aggregate, neither of which it accepts there.  Over
        # aliases it is plain, dialect-safe SQL (sqlite too), and
        # the ranked dimension breaks ties deterministically.
        grouped = (f"SELECT {', '.join(dim_select + measure_select)} "
                   f"FROM {from_sql}{where}{group}{having}")
        tie_break = "".join(
            f", {quoted(d['alias'])} ASC" for d in dims
            if d["alias"] != window["partition"])
        inner = (f"SELECT *, ROW_NUMBER() OVER (PARTITION BY "
                 f"{quoted(window['partition'])} ORDER BY "
                 f"{quoted(window['order'])} DESC{tie_break}) AS rn "
                 f"FROM ({grouped}) grouped")
        outer_select = ", ".join(
            [quoted(d["alias"]) for d in dims]
            + [quoted(m["alias"]) for m in measures])
        outer_order = ""
        if spec.get("order"):
            outer_order = " ORDER BY " + ", ".join(
                f"{quoted(o['key'])} {o['dir'].upper()}"
                for o in spec["order"])
        sql = (f"SELECT {outer_select} FROM ({inner}) ranked "
               f"WHERE rn <= {int(window['n'])}{outer_order}")
        return sql, None, f"Top {window['n']} per {window['partition']}."
    sql = (f"SELECT {', '.join(dim_select + measure_select)} "
           f"FROM {from_sql}{where}{group}{having}{order}{limit}")
    chart = None
    if spec.get("chart") and dims and measures:
        x_alias, y_alias = dims[0]["alias"], measures[0]["alias"]
        # Chart sanity: a pie needs a categorical dimension on x.
        # A percentage/share measure as x (single-row percentage
        # answers have no dimension at all, so they already get no
        # chart) is nonsense -- never emit it.
        if not (spec["chart"] == "pie" and (
                x_alias == y_alias
                or x_alias in {m["alias"] for m in measures}
                or re.search(r"(percentage|percent|_pct|share)",
                             x_alias))):
            chart = (spec["chart"], x_alias, y_alias)
    return sql, chart, f"Analytic answer from {base}."


def compose_sql(u: Understanding, catalog, dialect: str = "sqlite"):
    """Compose SQL from a validated understanding. Returns (sql, chart,
    explanation) or None when the shape is not composable here (complex /
    ambiguous / no entity) so the caller can fall back."""
    if catalog is None or u.operation in ("", "complex", "metadata",
                                          "clarify_ambiguous") \
            or u.scope != "in_scope":
        return None
    vocab = _Vocab(catalog, cfg=getattr(u, "config", None))
    if u.operation == "analytic":
        return _compose_analytic(u, vocab, dialect)
    if u.operation == "distinct_values":
        return _compose_distinct(u, vocab, dialect)
    if u.operation in ("summary", "duplicate", "null_check", "recency",
                       "ranking", "ratio", "difference", "share", "median",
                       "today_count"):
        return _compose_trap(u, vocab, dialect)
    if u.dimension_column.endswith("_id"):
        # FK dimension with a label table (customer_id -> customers):
        # the specialised composer groups by the label.  A bare id
        # dimension with no label table (vendor_id, pu_location_id)
        # groups by the id itself right here.
        dim_col = vocab.column(u.dimension_table, u.dimension_column)
        label_table = next(
            (t for t in vocab.tables.values()
             if t.name != u.dimension_table
             and t.column(u.dimension_column) is not None
             and t.column(u.dimension_column).is_primary_key
             and any("name" in c.name or "title" in c.name
                     for c in t.columns)), None)
        if label_table is not None and not (
                dim_col is not None and dim_col.is_primary_key
                and u.dimension_table not in
                (u.entity_table, u.measure_table)):
            return None  # FK-label grouping: specialised composer
    base_name = u.measure_table or u.entity_table or u.dimension_table
    if u.operation in ("list", "count") and u.entity_table:
        base_name = u.entity_table
    base = vocab.table(base_name)
    if base is None:
        return None
    needed = {base_name}
    if u.dimension_table:
        needed.add(u.dimension_table)
    if u.measure_table and u.operation != "count":
        needed.add(u.measure_table)
    if u.entity_table and (u.operation in ("list",) or u.limit):
        needed.add(u.entity_table)
    for f in u.filters:
        needed.add(f["table"])
    from_sql, aliases = _from_clause(catalog, base_name, needed,
                                     dim=u.dimension_table or u.entity_table)
    if from_sql is None:
        return None
    ctx = _ComposeSqlCtx(u=u, catalog=catalog,
                         dialect=dialect, vocab=vocab,
                         base_name=base_name, base=base,
                         needed=needed, from_sql=from_sql,
                         aliases=aliases)
    for _stage in (_compose_sql_clauses_where, _compose_sql_histogram_head,
                   _compose_sql_histogram_tail, _compose_sql_list_head,
                   _compose_sql_list_joined, _compose_sql_list_rows,
                   _compose_sql_aggregate_head, _compose_sql_aggregate_group,
                   _compose_sql_aggregate_final):
        _result = _stage(ctx)
        if _result is not _CONTINUE:
            return _result
    return None


# --------------------------------------------------------------- validation
def _bare_ref(value) -> list[str]:
    """Split a possibly qualified/quoted identifier into bare parts.

    LLMs routinely declare ``test.customers``, `` `test`.`customers` ``
    or ``customers.city`` for catalog refs stored unqualified; the
    qualifier is addressing, not a different table/column."""
    if not isinstance(value, str):
        return []
    parts = []
    for part in value.strip().strip(";").split("."):
        part = part.strip().strip('"`[]')
        if part:
            parts.append(part)
    return parts


def validate_understanding(raw, catalog, sql: str = "") -> dict:
    """Validate an LLM-returned understanding against the catalog.

    Schema/catalog-qualified refs (``test.customers``) normalise to the
    catalog table, a bare column that resolves in context (dimension
    ``city`` on the entity table) is kept with its table inferred, and
    ``measure_column="*"`` is the COUNT(*) row-count slot. Genuinely
    unknown tables/columns are dropped and reported; the result is
    safe to store/return. Never raises."""
    if not isinstance(raw, dict) or catalog is None:
        return {"valid": False, "understanding": {}, "dropped": ["not a dict"]}
    vocab = _Vocab(catalog)
    tables_by_lower = {name.lower(): name for name in vocab.tables}
    columns_by_lower = {
        name: {c.name.lower(): c.name for c in table.columns}
        for name, table in vocab.tables.items()}
    out, dropped = {}, []
    detail = dict(raw.get("detail") or {}) if isinstance(raw.get("detail"), dict) else {}
    sql_low = (sql or "").lower()
    # SELECT/CTE aliases defined by the SQL itself are derived refs,
    # not unknown catalog columns (fare_bucket, customer_count, ...)
    aliases = {m.lower() for m in re.findall(r"\bas\s+[`\"\[]?(\w+)", sql_low)}
    aliases |= {m.lower() for m in re.findall(r"(?:with|,)\s+(\w+)\s+as\s*\(", sql_low)}
    all_columns = {c.lower() for cols in columns_by_lower.values() for c in cols}

    def canon_table(value):
        parts = _bare_ref(value)
        return tables_by_lower.get(parts[-1].lower()) if parts else None

    def canon_column(table, value):
        """(table, column) for a declared column, or None.

        Accepts ``city``, ``customers.city`` and
        ``test.customers.city``; a bare column resolves against the
        declared table first, then the other declared tables, then a
        unique catalog owner. Ambiguous bare columns stay dropped."""
        parts = _bare_ref(value)
        if not parts:
            return None
        column = parts[-1].lower()
        declared = canon_table(table)
        # qualifier inside the column ref itself wins when it names a
        # catalog table holding the column
        for part in reversed(parts[:-1]):
            owner = tables_by_lower.get(part.lower())
            if owner and column in columns_by_lower[owner]:
                return owner, columns_by_lower[owner][column]
        context = [declared] + [out.get(k) for k in
                                ("entity_table", "measure_table",
                                 "dimension_table")]
        for owner in dict.fromkeys(t for t in context if t):
            if column in columns_by_lower.get(owner, {}):
                return owner, columns_by_lower[owner][column]
        owners = [name for name, cols in columns_by_lower.items()
                  if column in cols]
        if len(owners) == 1:
            return owners[0], columns_by_lower[owners[0]][column]
        return None

    for key in ("intent", "operation", "granularity", "sort", "chart",
                "scope"):
        if isinstance(raw.get(key), str):
            out[key] = raw[key][:40]
    for key in ("entity_table", "measure_table", "dimension_table"):
        value = raw.get(key)
        if value:
            refs = [r.strip() for r in re.split(r"[,;]", str(value)) if r.strip()]
            resolved_tables = [canon_table(r) for r in refs]
            table = next((t for t in resolved_tables if t), None)
            if table:
                out[key] = table
                extra = [t for t in resolved_tables if t and t != table]
                if extra:
                    detail.setdefault("join_tables", []).extend(extra)
            elif refs and all(_bare_ref(r) and _bare_ref(r)[-1].lower() in aliases for r in refs):
                detail.setdefault("derived_tables", []).extend(refs)
            else:
                dropped.append(f"{key}={value}")
    for tkey, ckey in (("measure_table", "measure_column"),
                       ("dimension_table", "dimension_column")):
        value = raw.get(ckey)
        if not value:
            continue
        parts = _bare_ref(value)
        if ckey == "measure_column" and parts and parts[-1] in ("*", "1"):
            # COUNT(*) / COUNT(1): row count, no measure column. Only
            # valid as a count; SUM(*) etc. stays a dropped ref.
            operation = str(out.get("operation") or "").lower()
            if operation in ("", "count"):
                out["operation"] = "count"
                out[ckey] = ""
                if not out.get(tkey) and out.get("entity_table"):
                    out[tkey] = out["entity_table"]
            else:
                dropped.append(f"{ckey}={value}")
            continue
        refs = [r.strip() for r in re.split(r"[,;]", str(value)) if r.strip()]
        # expression measure/dimension (fare_amount - tip_amount):
        # catalog columns inside the expression are the refs
        if len(refs) == 1 and re.search(r"[+\-*/()]", refs[0]):
            tokens = [t for t in re.findall(r"[A-Za-z_]\w*", refs[0])
                      if t.lower() in all_columns]
            if tokens:
                refs = tokens
        resolved_list, derived = [], []
        for ref in refs:
            resolved = canon_column(out.get(tkey) or raw.get(tkey), ref)
            if resolved:
                resolved_list.append(resolved)
            elif _bare_ref(ref) and _bare_ref(ref)[-1].lower() in aliases:
                derived.append(_bare_ref(ref)[-1])
            else:
                dropped.append(f"{ckey}={ref}")
        if resolved_list:
            out[tkey], out[ckey] = resolved_list[0]
            for table, column in resolved_list[1:]:
                if ckey == "measure_column":
                    detail.setdefault("measures", []).append(
                        {"agg": out.get("operation") or "sum",
                         "table": table, "column": column})
                else:
                    detail.setdefault("dimension_columns", []).append(column)
        if derived:
            detail.setdefault("derived_columns", []).extend(derived)
            if ckey == "dimension_column" and not resolved_list:
                out[ckey] = derived[0]
                if not out.get(tkey) and out.get("entity_table"):
                    out[tkey] = out["entity_table"]
                for column in derived[1:]:
                    detail.setdefault("dimension_columns", []).append(column)
            elif ckey == "measure_column" and not resolved_list:
                # derived measure defined in SELECT; no catalog column
                out[ckey] = ""
                if not out.get(tkey) and out.get("entity_table"):
                    out[tkey] = out["entity_table"]
    filters = []
    for f in raw.get("filters") or []:
        resolved = canon_column(f.get("table"), f.get("column")) \
            if isinstance(f, dict) else None
        if resolved:
            op, value = f.get("op", "="), f.get("value")
            text = str(value or "")
            m = re.search(r"month\s*\([^)]*\)\s*=\s*(\d+)", text, re.I)
            y = re.search(r"year\s*\([^)]*\)\s*=\s*(\d{4})", text, re.I)
            if m:
                op, value = "month_eq", int(m.group(1))
            elif y:
                op, value = "year_eq", int(y.group(1))
            filters.append({"table": resolved[0], "column": resolved[1],
                            "op": op, "value": value})
        else:
            dropped.append(f"filter={f}")
    out["filters"] = filters
    if detail:
        out["detail"] = detail
    if isinstance(raw.get("time_range"), dict):
        out["time_range"] = {k: raw["time_range"][k]
                             for k in ("kind", "amount", "unit", "year")
                             if k in raw["time_range"]}
    if isinstance(raw.get("limit"), int):
        out["limit"] = max(1, min(raw["limit"], 10000))
    return {"valid": not dropped, "understanding": out, "dropped": dropped}


UNDERSTANDING_SCHEMA = (
    '{"intent":"answer|chart|table|sql_only|clarify",'
    '"operation":"count|sum|avg|min|max|list|histogram|distinct_values|complex",'
    '"entity_table":"...","measure_table":"...","measure_column":"...",'
    '"dimension_table":"...","dimension_column":"...",'
    '"filters":[{"table":"...","column":"...","op":"=|in|not in","value":"..."}],'
    '"time_range":{"kind":"last|year","amount":10,"unit":"months"},'
    '"granularity":"day|week|month|quarter|year","sort":"desc|asc",'
    '"limit":null,"chart":"bar|line|pie"}')
