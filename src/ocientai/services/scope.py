"""Scope guard: decide BEFORE any DB query or SQL generation whether a
question is greeting/chitchat, out-of-scope, ambiguous, or an in-scope data
question about the connected database.

Deterministic rules first (greetings, weather/news/general-knowledge/coding
patterns), then retrieval relevance of the question against the actual
catalog/glossary/metrics. Out-of-scope questions never reach the LLM or DB.
"""
import re
import unicodedata

from ocientai.services.retrieval import tokenize

def _rules(tenant_id: str = "") -> dict:
    """Scope rules from config/scope.toml (hot-reloaded, per-tenant)."""
    from ocientai.services.rules_config import load_rules
    return load_rules("scope", tenant_id)


def _catalog_tokens(catalog, glossary, metrics) -> set:
    tokens = set()
    if catalog:
        for table in catalog.tables:
            tokens.update(tokenize(table.name))
            tokens.update(tokenize(table.comment or ""))
            for col in table.columns:
                tokens.update(tokenize(col.name))
                tokens.update(tokenize(str(v)) for v in [])  # values matched separately
                for v in col.distinct_values[:30]:
                    tokens.update(tokenize(str(v)))
    for term in glossary or []:
        tokens.update(tokenize(term.term))
        for syn in term.synonyms:
            tokens.update(tokenize(syn))
    for metric in metrics or []:
        tokens.update(tokenize(metric.get("name", "")))
        tokens.update(tokenize(metric.get("definition", "")))
    return tokens


def relevance(question: str, catalog, glossary=None, metrics=None) -> float:
    """Fraction of question content tokens that appear in catalog/glossary."""
    q_tokens = [t for t in tokenize(question) if len(t) > 2]
    if not q_tokens:
        return 0.0
    known = _catalog_tokens(catalog, glossary, metrics)
    def variants(t):
        yield t; yield t.rstrip("s"); yield t + "s"
        for suffix in ("ing", "ed", "es"):
            if t.endswith(suffix) and len(t) > len(suffix) + 2:
                yield t[:-len(suffix)]
        yield {"monthly": "month", "viewed": "view",
               "purchased": "purchase", "growth": "total"}.get(t, t)
    hits = sum(1 for t in q_tokens if any(v in known for v in variants(t)))
    return hits / len(q_tokens)


def _capabilities(catalog, metrics) -> str:
    tables = [t.name for t in catalog.tables][:8] if catalog else []
    metric_names = [m["name"] for m in (metrics or [])][:5]
    bits = []
    if tables:
        bits.append("tables: " + ", ".join(tables))
    if metric_names:
        bits.append("metrics: " + ", ".join(metric_names))
    return "; ".join(bits) or "the connected database"


def classify(question: str, catalog, glossary=None, metrics=None,
             threshold: float = 0.2, tenant_id: str = "") -> dict:
    """Return {scope, score, reason, answer} — answer set when we must not
    run any SQL (greeting / out_of_scope / ambiguous)."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question or "")).strip()
    caps = _capabilities(catalog, metrics)
    rules = _rules(tenant_id)
    if re.search(rules.get("greeting_regex", r"^$"), text, re.I):
        return {"scope": "greeting", "score": 0.0, "reason": "greeting/chitchat",
                "answer": f"Hello! I answer questions about your connected data "
                          f"({caps}). Try: \"how many rows\", \"total by status\", "
                          f"or \"chart by month\"."}
    if re.search(rules.get("metadata_regex", r"^$"), text, re.I):
        return {"scope": "in_scope", "score": 1.0, "reason": "metadata question",
                "answer": ""}
    # General understanding first: a parsed operation grounded in the
    # catalog (entity/measure/dimension/value/time) is in-scope however
    # it is worded; no catalog link at all is not.
    from ocientai.services import understanding as understanding_svc
    parsed = understanding_svc.understand(text, catalog, glossary, metrics,
                                         tenant_id=tenant_id)
    if parsed.operation == "clarify_ambiguous":
        return {"scope": "ambiguous", "score": 0.5,
                "reason": "understanding: clarify_ambiguous",
                "answer": (parsed.ambiguities[0] if parsed.ambiguities
                           else "Could you be more specific?"),
                "understanding": parsed.to_dict()}
    if parsed.scope == "in_scope" and parsed.operation not in ("",):
        return {"scope": "in_scope",
                "score": round(max(parsed.confidence, 0.5), 3),
                "reason": "understanding: " + ",".join(parsed.signals[:4]),
                "answer": "", "understanding": parsed.to_dict()}
    score = relevance(text, catalog, glossary, metrics)
    data_words = set(rules.get("data_words", []) or [])
    has_data_words = bool(set(tokenize(text)) & data_words)
    for entry in rules.get("out_of_scope", []) or []:
        label = entry.get("label", "out of scope")
        if re.search(entry.get("pattern_regex", r"^$"), text, re.I) \
                and score < max(threshold, 0.34):
            return {"scope": "out_of_scope", "score": round(score, 3),
                    "reason": label,
                    "answer": f"That's outside what I can answer — I only query your "
                              f"connected database ({caps}), so I didn't run any query. "
                              f"Ask me about your data instead, e.g. counts, totals, "
                              f"trends or top records."}
    if re.search(rules.get('vague_regex', r'^$'), text, re.I) or (not has_data_words and score == 0 and len(tokenize(text)) <= 3):
        return {"scope": "ambiguous", "score": round(score, 3), "reason": "too vague",
                "answer": f"Could you be more specific? I can answer questions about "
                          f"{caps} — for example a count, a total grouped by a column, "
                          f"or a chart over time."}
    if score < threshold and not has_data_words:
        return {"scope": "out_of_scope", "score": round(score, 3),
                "reason": "no relevance to catalog/glossary",
                "answer": f"That doesn't seem related to your connected data ({caps}), "
                          f"so I didn't run any query. Ask about your tables/metrics "
                          f"and I'll answer from the live database."}
    if score < threshold and len(set(tokenize(text)) & data_words) >= 3:
        return {"scope": "in_scope", "score": round(score, 3),
                "reason": "strong data-question shape", "answer": ""}
    if score < threshold and has_data_words:
        return {"scope": "ambiguous", "score": round(score, 3),
                "reason": "data-like words but no catalog match",
                "answer": f"I'm not sure which data you mean ({caps}). "
                          f"Could you name the table or metric?"}
    return {"scope": "in_scope", "score": round(score, 3), "reason": "catalog relevance",
            "answer": ""}
