"""Hybrid retrieval: BM25 over schema/glossary/values/examples + optional embeddings.

Embeddings are used only when an embedding endpoint is configured and reachable;
BM25 alone is the lightweight default and always works offline.
"""
import math
import re
from collections import Counter

from ocientai.adapters.embeddings import blend, dense_scores
from ocientai.domain.catalog import Catalog, GlossaryTerm, Table
from ocientai.services.tuning import tune, tune_list

STOP = set(tune_list("retrieval", "stop_words",
                     "the a an of in by for to and or is are how many much what show give me list top".split()))


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    return [t for t in tokens if t not in STOP]


class BM25:
    """Inverted index built once: idf + postings precomputed, so scoring
    touches only documents containing a query token."""

    def __init__(self, documents: list[str]):
        self.docs = [tokenize(d) for d in documents]
        self.avg_len = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        self.df = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.n = len(self.docs)
        self.idf = {t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                    for t, df in self.df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for idx, doc in enumerate(self.docs):
            for token, tf in Counter(doc).items():
                self.postings.setdefault(token, []).append((idx, tf))

    def scores(self, query: str) -> list[float]:
        out = [0.0] * self.n
        for token in tokenize(query):
            idf = self.idf.get(token)
            if idf is None:
                continue
            for idx, tf in self.postings.get(token, []):
                k1 = tune("retrieval", "bm25_k1", 1.5)
                b = tune("retrieval", "bm25_b", 0.75)
                denom = tf + k1 * (1 - b + b * len(self.docs[idx])
                                    / max(self.avg_len, 1))
                out[idx] += idf * tf * (k1 + 1) / denom
        return out


_INDEX_CACHE: dict[int, BM25] = {}


def cached_bm25(documents: list[str]) -> BM25:
    """Reuse index while documents unchanged (content-hash key); any
    catalog/glossary/example change yields a new key = auto-invalidation."""
    key = hash(tuple(documents))
    index = _INDEX_CACHE.get(key)
    if index is None:
        if len(_INDEX_CACHE) >= tune("retrieval", "index_cache_size", 8):
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
        index = _INDEX_CACHE[key] = BM25(documents)
    return index


def _table_document(table: Table, glossary: list[GlossaryTerm]) -> str:
    parts = [table.name, table.comment]
    for col in table.columns:
        parts.append(col.name)
        parts.extend(str(v) for v in col.distinct_values[:tune("retrieval", "distinct_values_in_doc", 20)])
    for term in glossary:
        if term.maps_to.startswith(table.name):
            parts.append(term.term)
            parts.extend(term.synonyms)
    return " ".join(parts)


def link_schema(question: str, catalog: Catalog, glossary: list[GlossaryTerm],
                top_k: int = 8, embedder=None) -> list[Table]:
    """Schema linking: relevant tables + join-path completion.

    Hybrid BM25+dense when an embedder is configured; BM25-only otherwise
    (and automatically if the embedding endpoint fails)."""
    if not catalog.tables:
        return []
    documents = [_table_document(t, glossary) for t in catalog.tables]
    scores = blend(cached_bm25(documents).scores(question),
                   dense_scores(embedder, question, documents))
    ranked = sorted(zip(scores, catalog.tables), key=lambda p: -p[0])
    chosen = [t for s, t in ranked if s > 0][:top_k] or [ranked[0][1]]
    chosen_names = {t.name for t in chosen}
    for join in catalog.joins:  # complete join paths between chosen tables
        if join.left_table in chosen_names and join.right_table not in chosen_names:
            extra = catalog.table(join.right_table)
            if extra and len(chosen) < top_k:
                chosen.append(extra)
                chosen_names.add(extra.name)
    return chosen


def ground_values(question: str, tables: list[Table]) -> list[dict]:
    """Match literals in the question to real distinct values (value grounding)."""
    lowered = question.lower()
    hits = []
    for table in tables:
        for col in table.columns:
            for value in col.distinct_values:
                if isinstance(value, str) and len(value) > tune("retrieval", "ground_value_min_len", 2) and value.lower() in lowered:
                    hits.append({"table": table.name, "column": col.name, "value": value})
    return hits


def retrieve_examples(question: str, examples: list[dict], top_k: int = 8,
                      embedder=None, max_per_table: int | None = None,
                      token_budget: int | None = None) -> list[dict]:
    """Dynamic few-shot: BM25 candidates reranked by embedding similarity.

    Diversity: at most ``max_per_table`` examples from any one table, so
    one big table cannot crowd out join/other-table patterns.
    Context-budget aware: when ``token_budget`` is given, examples are
    added best-first until the estimated prompt cost (chars/4) would
    exceed it; an over-long example is skipped for a shorter one.
    """
    if max_per_table is None:
        max_per_table = tune("retrieval", "max_examples_per_table", 3)
    if not examples:
        return []
    from ocientai.services.improvements import expire_examples
    examples = expire_examples(examples)["keep"]
    if not examples:
        return []
    documents = [e["question"] for e in examples]
    scores = blend(cached_bm25(documents).scores(question),
                   dense_scores(embedder, question, documents))
    ranked = sorted(zip(scores, examples), key=lambda p: -p[0])
    chosen, per_table, spent = [], {}, 0
    for score, example in ranked:
        if score <= 0 or len(chosen) >= top_k:
            continue
        table = example.get("table") or ""
        if table and per_table.get(table, 0) >= max_per_table:
            continue
        cost = max(1, (len(example.get("question", ""))
                       + len(example.get("sql", "")) + 24) // 4)
        if token_budget is not None and spent + cost > token_budget:
            continue
        chosen.append({**example, "_score": score})
        per_table[table] = per_table.get(table, 0) + 1
        spent += cost
    from ocientai.services.improvements import diverse_examples
    return [{k: v for k, v in e.items() if k != "_score"}
            for e in diverse_examples(chosen, top_k=top_k)]


def schema_prompt(tables: list[Table], catalog: Catalog, glossary: list[GlossaryTerm]) -> str:
    lines = []
    names = {t.name for t in tables}
    for table in tables:
        cols = []
        for col in table.columns:
            bits = [col.name, col.data_type or "TEXT"]
            if col.is_primary_key:
                bits.append("PK")
            if col.distinct_values:
                bits.append("values=" + "|".join(map(str, col.distinct_values[:tune("retrieval", "distinct_values_in_prompt", 12)])))
            cols.append(" ".join(bits))
        extra = ""
        if table.time_key:
            extra += f" TimeKey={table.time_key}"
        if table.clustering_key:
            extra += f" ClusteringKey={','.join(table.clustering_key)}"
        lines.append(f"TABLE {table.qualified} ({'; '.join(cols)}){extra}")
    for join in catalog.joins:
        if join.left_table in names and join.right_table in names:
            lines.append(f"JOIN {join.left_table}.{join.left_column} = {join.right_table}.{join.right_column}")
    relevant = [g for g in glossary if any(g.maps_to.startswith(n) for n in names)][:tune("retrieval", "glossary_terms_in_prompt", 20)]
    for term in relevant:
        lines.append(f"GLOSSARY {term.term} = {term.maps_to} ({term.definition})")
    return "\n".join(lines)
