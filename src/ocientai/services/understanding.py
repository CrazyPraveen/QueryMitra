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
            # compound spelling customers actually type: orderitems,
            # orderitem, customerid -- squashed form of any catalog
            # table/column name, derived from the catalog, never listed
            self._add(table.name.replace("_", ""), ("table", table.name, ""))
            self._add(_singular(table.name).replace("_", ""),
                      ("table", table.name, ""))
            for col in table.columns:
                phrase = col.name.replace("_", " ")
                self._add(phrase, ("column", table.name, col.name))
                self._add(col.name.replace("_", ""),
                          ("column", table.name, col.name))
                # distinctive last token, e.g. "city" -> customers.city
                last = _singular(phrase.split()[-1])
                if len(last) > 2 and last not in ("id", "name", "amount",
                                                  "total", "value", "price"):
                    self._add(last, ("column", table.name, col.name),
                              weak=True)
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
            self._add(term.term.lower(), kind)
            for syn in term.synonyms or []:
                self._add(str(syn).lower(), kind)
        for metric in metrics or []:
            self._add(str(metric.get("name", "")).lower(), ("term", "", ""))
        self.words = set()
        for phrase in self.phrases:
            self.words.add(phrase.replace(" ", ""))  # compound form known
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
    dtype = (col.data_type or "").lower()
    if dtype:
        return any(t in dtype for t in NUMERIC_TYPES)
    return any(h in col.name for h in MEASURE_HINTS + ("quantity",))


def _is_date(col) -> bool:
    return any(h in col.name for h in DATE_HINTS) or any(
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
        "tomorrow", "placed"}
    fixed, notes = [], []
    for token in _tokens(text):
        if token in known or token.isdigit() or len(token) < 3:
            fixed.append(token)
            continue
        if len(token) == 3:
            match = difflib.get_close_matches(token, known, n=1,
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
        date_col = _default_date_col(table)
        if date_col:
            num = re.search(r"\b(\d+)\b", text)
            limit = int(num.group(1)) if num else (
                few if re.search(r"\b(few|some|sample)\b", text)
                else 1 if re.search(
                    r"\b(latest|newest|oldest|earliest|last|first)\b", text)
                and not re.search(r"\brecent\b", text)
                else int(cfg.threshold("recent_limit", 10)))
            # 'latest signup date' -> MAX(date), single value
            if re.search(r"\b(latest|newest|oldest|earliest)\b", text) and \
                    any(_singular(c.name.split("_")[-1]) in
                        [_singular(t) for t in _tokens(text)]
                        for c in table.columns if _is_date(c)) and \
                    re.search(r"\bdate\b", text):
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
    if re.search(r"\b(sql|query) (for|to)\b|give me (the )?sql|write (a )?query", text):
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
    (vocab, u, padded, col_hits, dim_words) = (
        ctx.vocab, ctx.u, ctx.padded, ctx.col_hits, ctx.dim_words)
    # measure: explicit numeric column phrase, else revenue-word -> measure col
    revenueish = any(w in padded for w in
                     (" revenue ", " sales ", " income ", " earnings ",
                      " spending ", " spent ", " varumanam ", " virpanai "))
    col_hits.sort(key=lambda h: (
        h[1] != h[2][2].replace("_", " "),  # explicit column phrase first
        h[2][1] != u.entity_table, h[0]))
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
        if phrase in ("count", "total", "sum", "average", "avg") and \
                phrase != cname.replace("_", " "):
            continue  # agg word alone is not a measure column
        if _is_numeric(col) and not cname.endswith("_id") \
                and not u.measure_column:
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
        u.distinct_columns = distinct["columns"]
        u.distinct_mode = distinct["mode"]
        u.sample_limit = distinct["sample_limit"]
        u.measure_table = u.measure_column = ""
        u.dimension_table = u.dimension_column = ""
        if distinct["tables"]:
            u.entity_table = distinct["tables"][0]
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


def understand(question: str, catalog, glossary=None, metrics=None,
               config=None, tenant_id: str = "") -> Understanding:
    cfg = _cfg(config, tenant_id)
    agg_words, granularity_words = cfg.agg(), cfg.granularity()
    histogram_words = cfg.vocab("histogram_words") or histogram_words
    chart_words = cfg.vocab("chart_words") or chart_words
    complex_markers = cfg.vocab("complex_markers") or complex_markers
    stop_words = set(cfg.vocab("stop_words")) or STOP
    normalised, _lang = entity_link.normalise_question(
        question or "", tenant_id)
    vocab = _Vocab(catalog, glossary, metrics)
    _voice = normalised.lower()
    _voice = re.sub(r"\bsome of\b", "sum of", _voice)
    _voice = re.sub(r"\bbuy\b(?=\s+\w+\s+(excluding|top|by)\b)",
                    "by", _voice)
    _voice = re.sub(r"\bodours\b|\bodors\b", "orders", _voice)
    text, typo_notes = _correct_typos(_voice, vocab, cfg)
    text = re.sub(r"[,;:()?!]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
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
            return _result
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
                        and _is_numeric(col) and not col.name.endswith("_id"):
                    return table.name, col.name
    # 2) global revenue measure, hint order first; item/detail tables
    #    only when explicitly preferred (revenue = orders.total_amount,
    #    never order_items.line_amount by accident)
    for hint in hints:
        for table in vocab.tables.values():
            if "item" in table.name and "item" not in prefer_table:
                continue
            for col in table.columns:
                if col.name == hint and _is_numeric(col):
                    return table.name, col.name
    for table in vocab.tables.values():
        if "item" in table.name and "item" not in prefer_table:
            continue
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


def compose_sql(u: Understanding, catalog, dialect: str = "sqlite"):
    """Compose SQL from a validated understanding. Returns (sql, chart,
    explanation) or None when the shape is not composable here (complex /
    ambiguous / no entity) so the caller can fall back."""
    if catalog is None or u.operation in ("", "complex", "metadata",
                                          "clarify_ambiguous") \
            or u.scope != "in_scope":
        return None
    vocab = _Vocab(catalog)
    if u.operation == "distinct_values":
        return _compose_distinct(u, vocab, dialect)
    if u.operation in ("summary", "duplicate", "null_check", "recency",
                       "ranking", "ratio", "difference", "share", "median",
                       "today_count"):
        return _compose_trap(u, vocab, dialect)
    if u.dimension_column.endswith("_id"):
        dim_col = vocab.column(u.dimension_table, u.dimension_column)
        if not (dim_col is not None and dim_col.is_primary_key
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
    '"operation":"count|sum|avg|min|max|list|histogram|distinct_values|complex",'
    '"entity_table":"...","measure_table":"...","measure_column":"...",'
    '"dimension_table":"...","dimension_column":"...",'
    '"filters":[{"table":"...","column":"...","op":"=|in|not in","value":"..."}],'
    '"time_range":{"kind":"last|year","amount":10,"unit":"months"},'
    '"granularity":"day|week|month|quarter|year","sort":"desc|asc",'
    '"limit":null,"chart":"bar|line|pie"}')
