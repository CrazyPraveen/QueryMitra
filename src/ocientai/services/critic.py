"""Layer 2+10+11: critic/verifier, cost hints, privacy masking.

Deterministic verifier (runs with any model, incl. mock): checks generated
SQL against catalog/glossary/metrics before execution. Issues are fed back
for one correction round; unfixable issues become warnings with explanations.
"""
import re

from ocientai.services.pipeline import PII_PATTERNS

SELECT_STAR = re.compile(r"SELECT\s+(DISTINCT\s+)?\*", re.I)
AGG = re.compile(r"\b(SUM|COUNT|AVG|MIN|MAX)\s*\(", re.I)


def verify_sql(sql: str, question: str, catalog, metrics=None) -> dict:
    issues, warnings = [], []
    if not sql:
        return {"ok": False, "issues": ["no SQL generated"], "warnings": []}
    lowered = sql.lower()
    known_tables = {t.name.lower() for t in catalog.tables} if catalog else set()
    used = {m.lower() for m in re.findall(r"\b(?:FROM|JOIN)\s+\"?\[?(\w+)", sql, re.I)}
    unknown = used - known_tables - {"select"}
    # CTE names are defined in WITH ... AS — exclude them
    ctes = {m.lower() for m in re.findall(r"(?:WITH|,)\s+(\w+)\s+AS\s*\(", sql, re.I)}
    unknown -= ctes
    if unknown:
        issues.append(f"unknown table(s): {', '.join(sorted(unknown))}")
    if SELECT_STAR.search(sql):
        warnings.append("SELECT * — project only needed columns (cost/privacy).")
    joins = len(re.findall(r"\bJOIN\b", sql, re.I))
    if joins and AGG.search(sql) and "group by" not in lowered:
        warnings.append("aggregate over a JOIN without GROUP BY — check fan-out double counting.")
    if joins >= 2 and "group by" in lowered and not re.search(r"\bWITH\b", sql, re.I):
        warnings.append("multi-join aggregation — consider aggregating in a CTE before joining.")
    q = question.lower()
    if re.search(r"\bby \w+", q) and "group by" not in lowered and AGG.search(sql):
        issues.append("question asks 'by <dimension>' but SQL has no GROUP BY")
    for metric in metrics or []:
        agg = metric["expression"].split("(")[0]
        col = metric["expression"].split(".")[-1].rstrip(")")
        if agg.lower() not in lowered or (col.lower() not in lowered
                and not (agg == "COUNT" and "count(*)" in lowered)):
            warnings.append(
                f"metric '{metric['name']}' should reuse {metric['expression']}")
    if catalog and catalog.adapter == "ocient":
        for table in catalog.tables:
            keys = ([table.time_key] if table.time_key else []) + list(table.clustering_key)
            if table.name.lower() in lowered and keys and \
                    not any(k.lower() in lowered for k in keys):
                warnings.append(
                    f"cost: {table.name} queried without TimeKey/Clustering "
                    f"filter ({', '.join(keys)}) — may scan many segments.")
    return {"ok": not issues, "issues": issues, "warnings": warnings}


def explain_block(reason: str) -> str:
    return (f"Blocked by guardrails: {reason}. OcientAI only runs read-only "
            "SELECT/WITH queries within row/time limits; rephrase as a "
            "read-only question or ask an admin to run it directly.")


def mask_rows(columns: list[str], rows: list, role: str = "owner",
              catalog=None) -> tuple[list, list[str]]:
    """Mask PII columns for restricted roles only (analyst/viewer/...).

    Owner/admin (the default) see their own data unmasked.
    Returns (rows, masked_columns)."""
    if role in ("admin", "owner") or not rows:
        return rows, []
    pii_cols = {}
    if catalog:
        for table in catalog.tables:
            for col in table.columns:
                if col.pii_tag:
                    pii_cols[col.name.lower()] = col.pii_tag
    masked_idx = []
    for i, col in enumerate(columns):
        tag = pii_cols.get(col.lower()) or next(
            (t for t, p in PII_PATTERNS.items() if p.search(col)), "")
        if tag:
            masked_idx.append((i, col))
    if not masked_idx:
        return rows, []
    out = []
    for row in rows:
        row = list(row)
        for i, _col in masked_idx:
            v = str(row[i]) if row[i] is not None else ""
            row[i] = (v[:1] + "***" + v[-4:]) if "@" in v and len(v) > 5 else "***"
        out.append(row)
    return out, [c for _i, c in masked_idx]
