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
from ocientai.services.tuning import tune, tune_dict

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
                for v in col.distinct_values[:tune("scope", "distinct_values_scanned", 30)]:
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
    q_tokens = [t for t in tokenize(question) if len(t) > tune("scope", "min_token_len", 2)]
    if not q_tokens:
        return 0.0
    known = _catalog_tokens(catalog, glossary, metrics)
    def variants(t):
        yield t; yield t.rstrip("s"); yield t + "s"
        for suffix in ("ing", "ed", "es"):
            if t.endswith(suffix) and len(t) > len(suffix) + 2:
                yield t[:-len(suffix)]
        yield tune_dict("scope", "stem_variants",
                        {"monthly": "month", "viewed": "view",
                         "purchased": "purchase", "growth": "total"}).get(t, t)
    hits = sum(1 for t in q_tokens if any(v in known for v in variants(t)))
    return hits / len(q_tokens)


def _capabilities(catalog, metrics) -> str:
    tables = [t.name for t in catalog.tables][:tune("scope", "capability_tables", 8)] if catalog else []
    metric_names = [m["name"] for m in (metrics or [])][:tune("scope", "capability_metrics", 5)]
    bits = []
    if tables:
        bits.append("tables: " + ", ".join(tables))
    if metric_names:
        bits.append("metrics: " + ", ".join(metric_names))
    return "; ".join(bits) or "the connected database"


def route_category(question: str, tenant_id: str = "",
                   operation: str = "") -> dict:
    """Universal scope-guard routing: DB discovery / retrieval /
    analytics / SQL generation+explain / data quality / visualization /
    reporting / troubleshooting are IN-SCOPE and routed to handlers.
    Only mutation/DDL, admin, backup/HA, external actions and general
    topics are out. Patterns live in config/scope.toml [[route]]."""
    rules = _rules(tenant_id)
    text = re.sub(r"\s+", " ", unicodedata.normalize(
        "NFKC", question or "")).strip()
    if re.match(r"(delete|update|insert|drop|truncate|alter|create|"
                r"remove all|erase|wipe)\b", text, re.I):
        return {"category": "mutation_ddl", "handler": "blocked_write",
                "in_scope": False}
    for entry in rules.get("out_of_scope", []) or []:
        if entry.get("label") in ("admin ops", "backup/HA",
                                  "external actions", "general topics",
                                  "translation", "stock price",
                                  "security") and re.search(
                entry.get("pattern_regex", r"^$"), text, re.I):
            return {"category": entry["label"].replace(" ", "_")
                    .replace("/", "_").lower(),
                    "handler": "redirect", "in_scope": False}
    for entry in rules.get("route", []) or []:
        if re.search(entry.get("pattern_regex", r"^$"), text, re.I):
            return {"category": entry.get("category", "data_retrieval"),
                    "handler": entry.get("handler", "query"),
                    "in_scope": True}
    if operation:
        return {"category": "data_retrieval", "handler": "query",
                "in_scope": True}
    return {"category": "general", "handler": "redirect",
            "in_scope": False}


def _classify_precheck(text, caps, rules, tenant_id, catalog=None):
    """Greeting / hard-out / metadata / routed-guidance verdicts, or
    None to continue with understanding + relevance."""
    if re.search(rules.get("greeting_regex", r"^$"), text, re.I):
        return {"scope": "greeting", "score": 0.0, "reason": "greeting/chitchat",
                "answer": f"Hello! I answer questions about your connected data "
                          f"({caps}). Try: \"how many rows\", \"total by status\", "
                          f"or \"chart by month\"."}
    # "Add <measure>" is a read-only analytics request (add a column to
    # the result), never a mutation — unless it names a schema object.
    if re.match(r"(add|include|also show|show also|also add)\b",
                text, re.I) and not re.search(
            r"\b(column|table|row|user|record|index|constraint|"
            r"database)\b", text, re.I):
        from ocientai.services import planner as _planner
        if _planner._resolve_add_measure(text, {}, catalog):
            return {"scope": "in_scope", "score": 1.0,
                    "reason": "add measure (read-only)", "answer": ""}
    # Universal guard hard-outs: admin / backup-HA / external actions,
    # translation, market prices and credential requests are out
    # however data-like the wording (mutation handled below).
    for entry in rules.get("out_of_scope", []) or []:
        if entry.get("label") in ("admin ops", "backup/HA",
                                  "external actions", "translation",
                                  "stock price", "security",
                                  "personal advice", "write request") \
                and not (entry.get("label") == "write request"
                         and re.search(r"\b(sql|query) (for|to)\b",
                                       text, re.I)) and re.search(
                entry.get("pattern_regex", r"^$"), text, re.I):
            if entry["label"] == "write request":
                answer = ("I only run read-only SELECT queries, so I "
                          "didn't run any query and didn't change any "
                          "data. Ask me to count, list or summarise "
                          "instead.")
            elif entry["label"] == "security":
                answer = ("I can't share passwords, credentials or "
                          "keys — and I never read them from your "
                          "database. Ask me a read-only question about "
                          f"your data instead ({caps}).")
            else:
                answer = ("That's outside what I can do — I only "
                          "answer read-only questions about your "
                          f"connected database ({caps}). I didn't "
                          "run any query or change anything.")
            return {"scope": "out_of_scope", "score": 0.0,
                    "reason": entry["label"], "answer": answer}
    if re.search(rules.get("metadata_regex", r"^$"), text, re.I):
        return {"scope": "in_scope", "score": 1.0, "reason": "metadata question",
                "answer": ""}
    _route = route_category(text, tenant_id)
    if _route["category"] in ("sql_explain", "troubleshooting"):
        guidance = (
            "Paste the SQL you want explained and I'll walk through "
            "what it selects, joins, filters and aggregates."
            if _route["category"] == "sql_explain" else
            "Empty/wrong results usually mean a filter excluded "
            "everything, a value spelling differs from the data, or "
            "the date range has no rows. Tell me the question and "
            "I'll re-check it against the actual values.")
        return {"scope": "ambiguous", "score": tune("scope", "ambiguous_score", 0.6),
                "reason": _route["category"], "answer": guidance}
    return None


def _understanding_result(text, catalog, glossary, metrics, tenant_id,
                          rules=None):
    # General understanding first: a parsed operation grounded in the
    # catalog (entity/measure/dimension/value/time) is in-scope however
    # it is worded; no catalog link at all is not.
    from ocientai.services import understanding as understanding_svc
    parsed = understanding_svc.understand(text, catalog, glossary, metrics,
                                         tenant_id=tenant_id)
    if parsed.scope == "out_of_scope" and \
            "write request" in parsed.signals:
        return {"scope": "out_of_scope", "score": 0.0,
                "reason": "write request (read-only)",
                "answer": "I only run read-only SELECT queries, so I "
                          "didn't change any data. Ask me to count, "
                          "list or summarise instead.",
                "understanding": parsed.to_dict()}
    if parsed.operation == "clarify_ambiguous":
        return {"scope": "ambiguous", "score": tune("scope", "clarify_score", 0.5),
                "reason": "understanding: clarify_ambiguous",
                "answer": (parsed.ambiguities[0] if parsed.ambiguities
                           else "Could you be more specific?"),
                "understanding": parsed.to_dict()}
    if any(str(sig).startswith("typo:") for sig in parsed.signals):
        # a typo-guessed catalog link ("prime" -> "price") must not
        # pull an explicitly out-of-scope topic into the database
        for entry in (rules or {}).get("out_of_scope", []) or []:
            if re.search(entry.get("pattern_regex", r"^$"), text, re.I):
                return {"scope": "out_of_scope", "score": 0.0,
                        "reason": entry.get("label", "out of scope"),
                        "answer": "That's outside what I can answer — "
                                  "I only query your connected "
                                  "database, so I didn't run any "
                                  "query. Ask me about your data "
                                  "instead.",
                        "understanding": parsed.to_dict()}
    if parsed.scope == "in_scope" and parsed.operation not in ("",):
        return {"scope": "in_scope",
                "score": round(max(parsed.confidence, tune("scope", "in_scope_min_score", 0.5)), 3),
                "reason": "understanding: " + ",".join(parsed.signals[:tune("scope", "signals_shown", 4)]),
                "answer": "", "understanding": parsed.to_dict()}
    return None


def _relevance_result(text, catalog, glossary, metrics, threshold, caps,
                      rules):
    score = relevance(text, catalog, glossary, metrics)
    data_words = set(rules.get("data_words", []) or [])
    has_data_words = bool(set(tokenize(text)) & data_words)
    for entry in rules.get("out_of_scope", []) or []:
        label = entry.get("label", "out of scope")
        if re.search(entry.get("pattern_regex", r"^$"), text, re.I) \
                and score < max(threshold, tune("scope", "no_data_words_threshold_floor", 0.34)):
            return {"scope": "out_of_scope", "score": round(score, 3),
                    "reason": label,
                    "answer": f"That's outside what I can answer — I only query your "
                              f"connected database ({caps}), so I didn't run any query. "
                              f"Ask me about your data instead, e.g. counts, totals, "
                              f"trends or top records."}
    if re.search(rules.get('vague_regex', r'^$'), text, re.I) or (not has_data_words and score == 0 and len(tokenize(text)) <= tune("scope", "vague_max_tokens", 3)):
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
    if score < threshold and len(set(tokenize(text)) & data_words) >= tune("scope", "data_words_min_overlap", 3):
        return {"scope": "in_scope", "score": round(score, 3),
                "reason": "strong data-question shape", "answer": ""}
    if score < threshold and has_data_words:
        return {"scope": "ambiguous", "score": round(score, 3),
                "reason": "data-like words but no catalog match",
                "answer": f"I'm not sure which data you mean ({caps}). "
                          f"Could you name the table or metric?"}
    return {"scope": "in_scope", "score": round(score, 3), "reason": "catalog relevance",
            "answer": ""}


def _classify_inner(question: str, catalog, glossary=None, metrics=None,
             threshold: float | None = None, tenant_id: str = "") -> dict:
    """Return {scope, score, reason, answer} — answer set when we must not
    run any SQL (greeting / out_of_scope / ambiguous)."""
    if threshold is None:
        threshold = tune("scope", "default_threshold", 0.2, tenant_id)
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question or "")).strip()
    caps = _capabilities(catalog, metrics)
    rules = _rules(tenant_id)
    precheck = _classify_precheck(text, caps, rules, tenant_id, catalog)
    if precheck is not None:
        return precheck
    understood = _understanding_result(text, catalog, glossary, metrics,
                                       tenant_id, rules)
    if understood is not None:
        return understood
    return _relevance_result(text, catalog, glossary, metrics, threshold,
                             caps, rules)

def classify(question: str, catalog, glossary=None, metrics=None,
             threshold: float | None = None, tenant_id: str = "") -> dict:
    """Classify + universal route (category/handler) for observability."""
    out = _classify_inner(question, catalog, glossary, metrics,
                          threshold=threshold, tenant_id=tenant_id)
    route = route_category(question, tenant_id)
    if out.get("scope") == "in_scope" and not route["in_scope"]:
        route = {"category": "data_retrieval", "handler": "query",
                 "in_scope": True}
    if out.get("scope") == "greeting":
        route = {"category": "conversation", "handler": "conversation",
                 "in_scope": True}
    out["route"] = route["category"]
    out["handler"] = route["handler"]
    return out
