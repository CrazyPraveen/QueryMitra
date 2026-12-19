"""First-connect preflight / doctor.

Checks everything that commonly goes wrong the first time a real
database (Ocient first) is connected, and reports each as ok / warn /
fail with a plain-English detail and fix. Never raises, never mutates
the database or the store, and never echoes credentials.
"""
import re
from collections import Counter

_SECRET = re.compile(
    r"(?i)(password|passwd|pwd|token|secret)\s*=\s*[^;\s&]+|"
    r"://[^/@\s:]+:[^/@\s]+@")


def redact(text: str) -> str:
    return _SECRET.sub(lambda m: (m.group(0).split("=")[0] + "=***")
                       if "=" in m.group(0) else "://***@", str(text))


def classify_connection_error(exc: BaseException, adapter: str = "") -> dict:
    """Map a raw driver error to a friendly category + fix."""
    msg = redact(str(exc))
    low = msg.lower()
    rules = [
        ("missing_dsn", ("set oa_", "dsn", "connection string"),
         "No connection string configured.",
         "Set OA_DB_DSN (or the adapter's DSN env var) to a read-only "
         "connection string, then restart."),
        ("driver_missing", ("no module named", "modulenotfounderror",
                            "importerror", "driver not found"),
         "The database driver is not installed.",
         f"Install it: pip install 'ocientai[{adapter or 'ocient'}]'."),
        ("auth", ("password authentication", "authentication failed",
                  "login failed", "access denied for user",
                  "invalid username", "invalid credentials",
                  "wrong password"),
         "The database rejected the username/password.",
         "Check the credentials in OA_DB_DSN; use a read-only user and "
         "confirm the account is not locked/expired."),
        ("permission", ("permission denied", "not authorized",
                        "insufficient privilege", "view queries",
                        "must be owner", "access denied"),
         "Connected, but the user lacks a needed privilege.",
         "Grant SELECT on the schemas plus information_schema access; "
         "for history mining Ocient needs VIEW QUERIES (or own-query "
         "visibility)."),
        ("database_missing", ("database does not exist", "unknown database",
                              "no such database", "invalid database"),
         "The named database does not exist on that server.",
         "Fix the database name in OA_DB_DSN."),
        ("tls", ("ssl", "tls", "certificate"),
         "TLS/SSL negotiation failed.",
         "Check sslmode / certificate settings in the DSN against the "
         "server's requirements."),
        ("network", ("connection refused", "timed out", "timeout",
                     "unreachable", "name or service not known",
                     "could not translate host", "nodename nor servname",
                     "connection reset", "eof occurred"),
         "Could not reach the database server.",
         "Check host/port in OA_DB_DSN, firewall/VPN, and that the "
         "server is up. From a cloud host, the DB must be reachable "
         "from that network."),
    ]
    for category, needles, friendly, fix in rules:
        if any(n in low for n in needles):
            return {"category": category, "message": friendly,
                    "fix": fix, "detail": msg[:300]}
    return {"category": "unknown",
            "message": "Connection failed with an unrecognised error.",
            "fix": "Check OA_DB_DSN and server logs; detail below is "
                   "the driver's own message (credentials redacted).",
            "detail": msg[:300]}


def _check(checks, name, status, detail, fix=""):
    checks.append({"name": name, "status": status,
                   "detail": detail, "fix": fix})


def _check_llm_mode(checks, config):
    provider = getattr(config.llm, "provider", "mock")
    if provider == "mock":
        _check(checks, "llm_mode", "warn",
               "Mock/demo mode: rule-based answers on the sample schema, "
               "NOT real AI. Questions about your real tables will "
               "clarify or fail until a model is connected.",
               "Set OA_LLM_PROVIDER=openai_compatible (or ollama), "
               "OA_LLM_BASE_URL and OA_LLM_MODEL.")
    else:
        _check(checks, "llm_mode", "ok",
               f"Real model provider '{provider}' "
               f"({getattr(config.llm, 'model', '')}).")
    return provider


def _check_connection(checks, adapter, name, dialect):
    try:
        adapter.execute_readonly("SELECT 1 AS oa_ok", 1, 10)
        _check(checks, "connection", "ok",
               f"Connected to {name} (dialect: {dialect}); "
               "SELECT 1 succeeded.")
        return True
    except Exception as exc:
        err = classify_connection_error(exc, name)
        _check(checks, "connection", "fail",
               f"{err['message']} [{err['category']}] {err['detail']}",
               err["fix"])
        return False


def _check_schema_discovery(checks, adapter, name, connected):
    live = None
    if connected:
        try:
            live = adapter.fetch_catalog()
            if not live.tables:
                _check(checks, "schema_discovery", "fail",
                       "Connected, but information_schema returned 0 "
                       "tables: wrong database/schema, or the user "
                       "cannot see any tables.",
                       "Confirm the database in OA_DB_DSN and grant "
                       "SELECT/USAGE on the schemas you want to query.")
            else:
                cols = sum(len(t.columns) for t in live.tables)
                _check(checks, "schema_discovery", "ok",
                       f"{len(live.tables)} tables, {cols} columns, "
                       f"{len(live.joins)} declared joins visible.")
        except Exception as exc:
            err = classify_connection_error(exc, name)
            _check(checks, "schema_discovery", "fail",
                   f"Catalog fetch failed: {err['message']} "
                   f"{err['detail']}", err["fix"])
    return live


def _check_stored_metadata(checks, store, live):
    stored = None
    try:
        stored = store.load_catalog()
    except Exception as exc:
        _check(checks, "stored_metadata", "fail",
               f"Metadata store unreadable: {redact(str(exc))[:200]}",
               "Check OA_STORE_PATH is writable; rerun Run All.")
    if stored is None or not stored.tables:
        _check(checks, "stored_metadata", "fail",
               "No stored catalog yet: questions cannot be answered "
               "against this database.",
               "Run All (metadata + profiling + glossary) once.")
    else:
        _check(checks, "stored_metadata", "ok",
               f"{len(stored.tables)} tables stored "
               f"(catalog v{store.catalog_version()}).")
        if live and live.tables:
            live_names = {t.name.lower() for t in live.tables}
            stored_names = {t.name.lower() for t in stored.tables}
            added = sorted(live_names - stored_names)
            removed = sorted(stored_names - live_names)
            if added or removed:
                _check(checks, "metadata_freshness", "warn",
                       f"Stored metadata is stale: {len(added)} new "
                       f"table(s) {added[:5]}, {len(removed)} removed "
                       f"{removed[:5]}. Answers may use old schema.",
                       "Run drift check / Run All to refresh.")
            else:
                _check(checks, "metadata_freshness", "ok",
                       "Stored tables match the live database.")
    return stored


def _check_profiling_and_keys(checks, catalog, name):
    tables = catalog.tables
    profiled = [t for t in tables
                if t.row_count is not None and any(
                    c.distinct_count is not None for c in t.columns)]
    _check(checks, "profiling",
           "ok" if len(profiled) == len(tables) else "warn",
           f"{len(profiled)}/{len(tables)} tables profiled "
           "(row counts, distinct values for value grounding).",
           "" if len(profiled) == len(tables)
           else "Run Profiling; unprofiled columns cannot be "
                "value-grounded, so literal filters may miss "
                "(case/spelling) and return empty results.")
    with_keys = [t for t in tables if t.time_key or t.clustering_key]
    if name == "ocient":
        _check(checks, "timekey_clustering",
               "ok" if with_keys else "warn",
               f"{len(with_keys)}/{len(tables)} tables have a "
               "TimeKey/Clustering Key recorded."
               + ("" if with_keys else
                  " sys catalog may be unavailable to this user, "
                  "or tables have no keys: huge-table key-filter "
                  "guards and cost warnings will be weaker."),
               "" if with_keys else
               "Grant sys-catalog read access if keys exist; "
               "otherwise rely on row/timeout caps.")


def _check_huge_tables_and_joins(checks, catalog, config):
    tables = catalog.tables
    huge = [t for t in tables if (t.row_count or 0) >= int(
        config.guard_flag("huge_table_rows", 10_000_000))]
    if huge:
        _check(checks, "huge_tables", "warn",
               f"{len(huge)} huge table(s) "
               f"{[t.name for t in huge[:5]]}: SELECT * blocked, "
               "key filter required, profiling sampled — "
               "distinct counts are labelled estimates.",
               "Ask with a date/key range; never expect exact "
               "distinct counts from sampled profiles.")
    no_pk = [t.name for t in tables
             if not any(c.is_primary_key for c in t.columns)]
    declared = sum(1 for j in catalog.joins
                   if getattr(j, "source", "") == "declared")
    _check(checks, "joins",
           "ok" if catalog.joins else "warn",
           f"{len(catalog.joins)} joins known ({declared} declared, "
           f"{len(catalog.joins) - declared} inferred); "
           f"{len(no_pk)} table(s) without a primary key "
           f"{no_pk[:5]} — fan-out double-counting risk on joins.",
           "" if catalog.joins else
           "No joins detected: cross-table questions may clarify "
           "or guess. Declare FKs or approve inferred joins.")


def _check_catalog_quality(checks, stored, live, name, config):
    catalog = stored if (stored and stored.tables) else live
    if catalog and catalog.tables:
        _check_profiling_and_keys(checks, catalog, name)
        _check_huge_tables_and_joins(checks, catalog, config)


def _check_glossary_metrics(checks, store, stored):
    glossary = store.load_glossary() if stored else []
    metrics = store.load_metrics() if stored else []
    _check(checks, "glossary_metrics",
           "ok" if glossary else "warn",
           f"{len(glossary)} glossary terms, {len(metrics)} metrics.",
           "" if glossary else "Run Glossary to build terms/metrics.")


def _check_few_shot_examples(checks, store, config):
    examples = store.examples()
    by_source = Counter(e.get("source") or "?" for e in examples)
    by_table = store.examples_by_table()
    per_table = int(getattr(config, "examples_per_table", 10))
    top_k = int(getattr(config, "top_k_examples", 8))
    _check(checks, "few_shot_examples",
           "ok" if examples else "warn",
           f"{len(examples)} few-shot examples stored "
           f"(by source: {dict(by_source)}; by table: {by_table}). "
           f"Seeding creates up to {per_table} execution-verified "
           f"examples per table; each question retrieves the top "
           f"{top_k} most relevant from the whole pool.",
           "" if examples else "Run All/Glossary to seed examples.")
    return examples, by_source, by_table, per_table, top_k


def _check_completed_query_history(checks, adapter, name, settings):
    fetch = getattr(adapter, "fetch_query_history", None)
    if fetch is None:
        _check(checks, "completed_query_history", "warn",
               f"{name} adapter has no completed-query history "
               "source; few-shots come from seeds/feedback only.")
    else:
        try:
            rows = fetch(limit=5,
                         source=settings.get("source", "auto"))
        except Exception as exc:
            rows = []
            _check(checks, "completed_query_history", "warn",
                   "History fetch errored: "
                   f"{redact(str(exc))[:200]}",
                   "For Ocient, sys.completed_queries needs "
                   "VIEW QUERIES or own-query visibility.")
        else:
            _check(checks, "completed_query_history",
                   "ok" if rows else "warn",
                   f"{len(rows)} recent completed quer"
                   f"{'y' if len(rows) == 1 else 'ies'} readable. "
                   + ("" if rows else
                      "Empty: sys catalog unavailable, no "
                      "privilege, or no history yet — mining will "
                      "queue nothing."),
                   "" if rows else
                   "Grant VIEW QUERIES (Ocient) if you want "
                   "history-mined few-shots.")


def _check_history(checks, store, adapter, name, config, connected):
    pending = store.history_candidates("pending")
    settings = getattr(config, "history_mining", None) or {}
    if connected:
        _check_completed_query_history(checks, adapter, name, settings)
    auto = bool(settings.get("auto_approve")) or bool(
        settings.get("auto_approve_threshold"))
    _check(checks, "history_approval",
           "warn" if auto else "ok",
           f"{len(pending)} mined candidate(s) awaiting approval. "
           + ("Auto-approve is ON: mined SQL becomes few-shot "
              "without human review — false-result risk."
              if auto else
              "Auto-approve is OFF: mined questions only become "
              "few-shot after you approve them "
              "(history-queue / history-approve)."),
           "Review the queue; keep auto-approve off for a new DB."
           if auto or pending else "")
    return pending


def run_preflight(adapter, store, config) -> dict:
    checks: list[dict] = []
    name = getattr(adapter, "name", "unknown")
    dialect = getattr(adapter, "dialect", "ansi")
    provider = _check_llm_mode(checks, config)
    connected = _check_connection(checks, adapter, name, dialect)
    live = _check_schema_discovery(checks, adapter, name, connected)
    stored = _check_stored_metadata(checks, store, live)
    _check_catalog_quality(checks, stored, live, name, config)
    _check_glossary_metrics(checks, store, stored)
    examples, by_source, by_table, per_table, top_k = \
        _check_few_shot_examples(checks, store, config)
    pending = _check_history(checks, store, adapter, name, config,
                             connected)
    summary = Counter(c["status"] for c in checks)
    ready = connected and bool(stored and stored.tables)
    return {
        "adapter": name, "dialect": dialect,
        "llm_provider": provider, "mock_mode": provider == "mock",
        "ready_for_questions": ready,
        "summary": {"ok": summary.get("ok", 0),
                    "warn": summary.get("warn", 0),
                    "fail": summary.get("fail", 0)},
        "few_shot": {"total": len(examples),
                     "by_source": dict(by_source),
                     "by_table": by_table,
                     "seed_per_table": per_table,
                     "retrieved_per_question": top_k,
                     "pending_history_candidates": len(pending)},
        "checks": checks,
        "next_steps": [c["fix"] for c in checks
                       if c["status"] != "ok" and c["fix"]],
    }
