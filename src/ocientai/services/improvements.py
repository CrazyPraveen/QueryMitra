"""Catalog-derived improvement layers (v1.10).

Every function derives names/values from the supplied catalog, glossary,
examples or rows.  No business-domain vocabulary is baked in: the same code
works for housing, hospital, network or any other schema.  Language-level
cues (email shape, date shape) are generic data shapes, not domain terms.
"""
from __future__ import annotations

import ast
import hashlib
import html
import json
import math
import operator
import re
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone

# ---------------------------------------------------------------- utilities
def _norm(text) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()

def _tokens(text) -> set[str]:
    return set(_norm(text).split())

def _dict(obj):
    return asdict(obj) if is_dataclass(obj) else dict(obj or {})

# ------------------------------------------------------- metadata / profile
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE = re.compile(r"^\+?[\d][\d\s().-]{6,}\d$")
_URL = re.compile(r"^https?://", re.I)
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2})?")
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

def semantic_type(column) -> dict:
    """Infer a generic semantic type from name, declared type and samples."""
    col = _dict(column)
    name = _norm(col.get("name")).replace(" ", "_")
    samples = [v for v in (col.get("sample_values") or col.get("distinct_values") or [])
               if v is not None][:50]
    strs = [str(v) for v in samples]
    checks = [("email", _EMAIL), ("url", _URL), ("uuid", _UUID),
              ("ip_address", _IP), ("phone", _PHONE), ("timestamp", _DATE)]
    for kind, rx in checks:
        if strs and sum(bool(rx.match(s)) for s in strs) >= max(1, len(strs) * .8):
            return {"column": col.get("name"), "semantic_type": kind,
                    "confidence": .95, "source": "sample_shape", "pii": kind in
                    ("email", "phone", "ip_address")}
    name_rules = [("email", ("email", "e_mail")), ("phone", ("phone", "mobile")),
                  ("url", ("url", "link")), ("currency", ("amount", "price", "cost", "fee")),
                  ("percentage", ("pct", "percent", "ratio")),
                  ("latitude", ("latitude", "_lat")), ("longitude", ("longitude", "_lon", "_lng")),
                  ("identifier", ("_id", "uuid", "guid")), ("timestamp", ("_at", "_ts", "date", "time"))]
    for kind, needles in name_rules:
        if any(n in name for n in needles):
            return {"column": col.get("name"), "semantic_type": kind,
                    "confidence": .75, "source": "column_name",
                    "pii": kind in ("email", "phone")}
    dtype = str(col.get("data_type") or "").lower()
    kind = ("numeric" if any(x in dtype for x in ("int", "float", "double", "decimal", "numeric"))
            else "boolean" if "bool" in dtype else "text")
    return {"column": col.get("name"), "semantic_type": kind,
            "confidence": .6, "source": "declared_type", "pii": False}

def pii_scan(column) -> dict:
    st = semantic_type(column)
    col = _dict(column)
    return {"column": col.get("name"), "pii": bool(st["pii"] or col.get("pii_tag")),
            "tag": col.get("pii_tag") or (st["semantic_type"] if st["pii"] else ""),
            "semantic_type": st["semantic_type"], "confidence": st["confidence"],
            "action": "mask_for_restricted_roles" if st["pii"] else "none"}

def join_confidence(catalog) -> list[dict]:
    """Score joins from declaration, key-ness, name and type agreement."""
    tables = {t.name.lower(): t for t in catalog.tables}
    out = []
    for j in catalog.joins:
        lt, rt = tables.get(j.left_table.lower()), tables.get(j.right_table.lower())
        lc = lt.column(j.left_column) if lt else None
        rc = rt.column(j.right_column) if rt else None
        score, reasons = (.98 if j.source == "declared" else .55), [j.source]
        if lc and lc.is_primary_key or rc and rc.is_primary_key:
            score += .12; reasons.append("primary_key_side")
        if _norm(j.left_column) == _norm(j.right_column):
            score += .1; reasons.append("same_column_name")
        if lc and rc and str(lc.data_type).lower() == str(rc.data_type).lower() and lc.data_type:
            score += .08; reasons.append("same_type")
        if lc and rc and lc.distinct_count and rc.distinct_count:
            ratio = min(lc.distinct_count, rc.distinct_count) / max(lc.distinct_count, rc.distinct_count)
            score += .05 * ratio; reasons.append("cardinality_overlap_proxy")
        out.append({**_dict(j), "confidence": round(min(score, .99), 3), "reasons": reasons})
    return sorted(out, key=lambda x: -x["confidence"])

def lineage(catalog, glossary=(), metrics=()) -> dict:
    nodes, edges = [], []
    for t in catalog.tables:
        nodes.append({"id": f"table:{t.name}", "kind": "table", "label": t.name,
                      "row_count": t.row_count})
        for c in t.columns:
            cid = f"column:{t.name}.{c.name}"
            nodes.append({"id": cid, "kind": "column", "label": f"{t.name}.{c.name}",
                          **semantic_type(c)})
            edges.append({"from": f"table:{t.name}", "to": cid, "kind": "contains"})
    for j in join_confidence(catalog):
        edges.append({"from": f"column:{j['left_table']}.{j['left_column']}",
                      "to": f"column:{j['right_table']}.{j['right_column']}",
                      "kind": "join", "confidence": j["confidence"]})
    for g in glossary:
        g = _dict(g); gid = f"term:{g.get('term')}"
        nodes.append({"id": gid, "kind": g.get("kind", "term"), "label": g.get("term")})
        if g.get("maps_to"):
            edges.append({"from": gid, "to": f"column:{g['maps_to']}", "kind": "maps_to"})
    for m in metrics:
        m = _dict(m); mid = f"metric:{m.get('name')}"
        nodes.append({"id": mid, "kind": "metric", "label": m.get("name")})
        for t in catalog.tables:
            if t.name.lower() in str(m.get("expression", "")).lower():
                edges.append({"from": mid, "to": f"table:{t.name}", "kind": "derived_from"})
    return {"nodes": nodes, "edges": edges}

def freshness_report(catalog, now=None, stale_hours=24) -> list[dict]:
    now = now or datetime.now(timezone.utc)
    out = []
    for t in catalog.tables:
        fresh = t.freshness or {}
        stamp = fresh.get("max_value") or fresh.get("updated_at") or fresh.get("profiled_at")
        age = None
        if stamp:
            try:
                dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
                if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
                age = round((now - dt).total_seconds() / 3600, 2)
            except ValueError:
                pass
        out.append({"table": t.name, "freshness": fresh, "age_hours": age,
                    "stale": age is not None and age > stale_hours,
                    "status": "unknown" if age is None else "stale" if age > stale_hours else "fresh"})
    return out

def histogram_bins(values, bins=10) -> list[dict]:
    nums = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums: return []
    lo, hi = min(nums), max(nums)
    if lo == hi: return [{"lo": lo, "hi": hi, "count": len(nums)}]
    width = (hi - lo) / max(1, bins); counts = [0] * max(1, bins)
    for v in nums: counts[min(len(counts)-1, int((v-lo)/width))] += 1
    return [{"lo": round(lo+i*width, 6), "hi": round(lo+(i+1)*width, 6), "count": c}
            for i, c in enumerate(counts)]

def profile_quality(catalog) -> dict:
    tables = []
    for t in catalog.tables:
        cols = []
        for c in t.columns:
            issues = []
            if c.null_pct is not None and c.null_pct > 50: issues.append("mostly_null")
            if c.distinct_count == 0 and (t.row_count or 0) > 0: issues.append("no_distinct_values")
            if c.quality_score is not None and c.quality_score < .7: issues.append("low_quality_score")
            cols.append({"column": c.name, "quality_score": c.quality_score,
                         "null_pct": c.null_pct, "distinct_count": c.distinct_count,
                         "histogram": c.histogram or histogram_bins(c.sample_values or []),
                         "semantic": semantic_type(c), "pii": pii_scan(c), "issues": issues})
        tables.append({"table": t.name, "row_count": t.row_count,
                       "quality_score": t.quality_score, "columns": cols,
                       "issue_count": sum(len(c["issues"]) for c in cols)})
    return {"tables": tables, "freshness": freshness_report(catalog),
            "joins": join_confidence(catalog)}

def incremental_plan(old, new) -> dict:
    """Which tables/columns need re-profiling between two catalogs."""
    if old is None:
        return {"full": True, "tables": [t.name for t in new.tables], "columns": {}}
    old_t = {t.name.lower(): t for t in old.tables}; changed, cols = [], {}
    for t in new.tables:
        o = old_t.get(t.name.lower())
        if o is None or o.row_count != t.row_count:
            changed.append(t.name); continue
        oc = {c.name.lower(): c for c in o.columns}
        diff = [c.name for c in t.columns if c.name.lower() not in oc or
                oc[c.name.lower()].data_type != c.data_type]
        if diff: changed.append(t.name); cols[t.name] = diff
    removed = [t.name for t in old.tables if t.name.lower() not in
               {x.name.lower() for x in new.tables}]
    return {"full": False, "tables": changed, "columns": cols, "removed_tables": removed,
            "skipped_tables": [t.name for t in new.tables if t.name not in changed]}

# ----------------------------------------------------------------- glossary
def glossary_conflicts(glossary, metrics=()) -> list[dict]:
    owners = defaultdict(list)
    for g in glossary:
        g = _dict(g)
        for word in [g.get("term")] + list(g.get("synonyms") or []):
            if word: owners[_norm(word)].append(g.get("term"))
    for m in metrics:
        m = _dict(m)
        for word in [m.get("name")] + list(m.get("synonyms") or []):
            if word: owners[_norm(word)].append(m.get("name"))
    return [{"word": w, "owners": sorted(set(o))} for w, o in sorted(owners.items())
            if len(set(o)) > 1]

def glossary_diff(old, new) -> dict:
    o = {_norm(_dict(x).get("term")): _dict(x) for x in old}
    n = {_norm(_dict(x).get("term")): _dict(x) for x in new}
    changed = []
    for k in sorted(o.keys() & n.keys()):
        fields = [f for f in ("definition", "synonyms", "maps_to", "kind", "source")
                  if o[k].get(f) != n[k].get(f)]
        if fields: changed.append({"term": n[k].get("term"), "fields": fields,
                                    "before": {f: o[k].get(f) for f in fields},
                                    "after": {f: n[k].get(f) for f in fields}})
    return {"added": [n[k].get("term") for k in sorted(n.keys()-o.keys())],
            "removed": [o[k].get("term") for k in sorted(o.keys()-n.keys())],
            "changed": changed}

def synonym_proposal(word, canonical, glossary=()) -> dict:
    conflicts = [c for c in glossary_conflicts(glossary) if c["word"] == _norm(word)]
    return {"word": str(word).strip().lower(), "canonical": str(canonical).strip(),
            "status": "pending", "conflicts": conflicts,
            "safe_to_approve": not conflicts}

# ------------------------------------------------------- retrieval / examples
def schema_recall(cases, catalog, glossary=(), top_k=8) -> dict:
    from ocientai.services.retrieval import link_schema
    rows, hits, total = [], 0, 0
    for case in cases:
        expected = {str(x).lower() for x in case.get("tables", [])}
        got = {t.name.lower() for t in link_schema(case["question"], catalog, list(glossary), top_k)}
        hit = len(expected & got); hits += hit; total += len(expected)
        rows.append({"question": case["question"], "expected": sorted(expected),
                     "got": sorted(got), "recall": round(hit/len(expected), 3) if expected else 1})
    return {"recall_at_k": round(hits/total, 4) if total else 1.0, "top_k": top_k, "cases": rows}

def _example_age_days(example, now=None):
    stamp = example.get("created_at") or example.get("updated_at")
    if not stamp: return None
    try:
        dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
        return ((now or datetime.now(timezone.utc)) - dt).days
    except ValueError: return None

def expire_examples(examples, max_age_days=365, now=None) -> dict:
    keep, expired = [], []
    for e in examples:
        age = _example_age_days(e, now)
        # Human-verified examples do not silently expire; seed/history do.
        stale = age is not None and age > max_age_days and e.get("source") not in ("human", "verified")
        (expired if stale else keep).append({**e, "age_days": age})
    return {"keep": keep, "expired": expired}

def diverse_examples(ranked, top_k=8, lambda_=0.7) -> list[dict]:
    """Maximal-marginal-relevance over question tokens (diversity)."""
    pool = list(ranked); chosen = []
    while pool and len(chosen) < top_k:
        def score(item):
            rel = float(item.get("_score", 1.0))
            sim = max((len(_tokens(item.get("question")) & _tokens(c.get("question"))) /
                       max(1, len(_tokens(item.get("question")) | _tokens(c.get("question"))))
                       for c in chosen), default=0)
            return lambda_ * rel - (1-lambda_) * sim
        best = max(pool, key=score); chosen.append(best); pool.remove(best)
    return chosen

def verified_match(question, examples=(), golden=()) -> dict | None:
    q = _norm(question)
    for e in examples:
        if _norm(e.get("question")) == q and e.get("source") in ("verified", "human", "approved", "feedback"):
            return {"verified": True, "badge": "Verified query", "source": e.get("source"),
                    "sql": e.get("sql")}
    for g in golden:
        if _norm(g.get("question")) == q and g.get("gold_sql"):
            return {"verified": True, "badge": "Verified query", "source": "golden",
                    "sql": g.get("gold_sql")}
    return None

# ------------------------------------------------------------ calibration etc
def intent_calibration(feedback=(), history=()) -> dict:
    bins = defaultdict(lambda: [0, 0])
    for row in list(feedback) + list(history):
        conf = row.get("confidence"); rating = row.get("rating", row.get("feedback"))
        if conf is None or rating is None: continue
        b = min(9, int(float(conf) * 10)); bins[b][1] += 1
        if float(rating) > 0: bins[b][0] += 1
    table = [{"bin": f"{b/10:.1f}-{(b+1)/10:.1f}", "n": n,
              "observed_accuracy": round(ok/n, 3) if n else None}
             for b, (ok, n) in sorted(bins.items())]
    return {"bins": table, "samples": sum(n for _, n in bins.values()),
            "method": "feedback_binned" if table else "insufficient_feedback"}

def calibrated_adjustment(confidence, calibration) -> float:
    for row in calibration.get("bins", []):
        lo = float(row["bin"].split("-")[0])
        if lo <= confidence < lo + .1 and row["n"] >= 5:
            return round(.5 * confidence + .5 * row["observed_accuracy"], 4)
    return confidence

def history_threshold_suggestion(candidates=(), decisions=()) -> dict:
    approved = [float(c.get("score", 0)) for c in list(candidates)+list(decisions)
                if c.get("status") == "approved"]
    rejected = [float(c.get("score", 0)) for c in list(candidates)+list(decisions)
                if c.get("status") == "rejected"]
    if approved and rejected:
        threshold = round((min(approved) + max(rejected)) / 2, 3)
        basis = "midpoint_approved_rejected"
    elif approved:
        threshold, basis = round(min(approved), 3), "lowest_approved"
    else:
        threshold, basis = 0, "no_decisions_keep_manual_approval"
    return {"suggested_auto_approve_threshold": threshold, "basis": basis,
            "approved": len(approved), "rejected": len(rejected),
            "auto_approve_recommended": bool(approved and not rejected and len(approved) >= 20)}

def cache_tuning(stats=None, hit_rate=None, ttl_seconds=3600) -> dict:
    stats = stats or {}
    rate = hit_rate if hit_rate is not None else stats.get("hit_rate")
    if rate is None and stats.get("hits") is not None:
        total = stats.get("hits", 0) + stats.get("misses", 0)
        rate = stats["hits"] / total if total else None
    if rate is None:
        return {"hit_rate": None, "ttl_seconds": ttl_seconds, "action": "collect_stats"}
    if rate < .2: ttl, action = max(300, ttl_seconds//2), "shorten_ttl_low_hit_rate"
    elif rate > .8: ttl, action = min(86400, ttl_seconds*2), "lengthen_ttl_high_hit_rate"
    else: ttl, action = ttl_seconds, "keep_ttl"
    return {"hit_rate": round(rate, 4), "ttl_seconds": ttl, "action": action}

# ------------------------------------------------------------ chart / narrator
CHART_TYPES = ("bar", "line", "pie", "donut", "scatter", "area", "heatmap", "table")

def chart_spec(columns, rows, requested="") -> dict | None:
    if len(columns) < 2 or not rows: return None
    req = str(requested or "").lower()
    numeric = [i for i in range(len(columns)) if any(isinstance(r[i], (int, float)) for r in rows if i < len(r))]
    temporal = any(w in columns[0].lower() for w in ("date", "time", "month", "day", "year", "_ts"))
    kind = req if req in CHART_TYPES else "line" if temporal else "scatter" if len(numeric) >= 2 and len(rows) > 20 else "bar"
    from ocientai.services.insights import chart_axes
    x_col, y_cols, series_col = chart_axes(columns, rows)
    return {"chart_type": kind, "x": x_col, "y": y_cols[0],
            "series": y_cols, "series_column": series_col,
            "export_formats": ["csv", "json", "svg"]}

def chart_export_svg(columns, rows, title="") -> str:
    vals = [(str(r[0]), float(r[1])) for r in rows[:30]
            if len(r) > 1 and isinstance(r[1], (int, float))]
    width, height, top = 720, 360, max((abs(v) for _, v in vals), default=1) or 1
    bars = []
    bw = width / max(1, len(vals))
    for i, (label, value) in enumerate(vals):
        h = abs(value) / top * 260
        bars.append(f'<rect x="{i*bw+4:.1f}" y="{300-h:.1f}" width="{max(2,bw-8):.1f}" '
                    f'height="{h:.1f}" fill="#4f7cff"><title>{html.escape(label)}: {value}</title></rect>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'role="img" aria-label="{html.escape(title or "chart")}">'
            f'<text x="8" y="20">{html.escape(title)}</text>' + "".join(bars) + "</svg>")

def narrator_provenance(insights, columns, rows, sql="") -> list[dict]:
    cells = {(str(c), str(r[i])) for i, c in enumerate(columns) for r in rows if i < len(r)}
    out = []
    for text in insights or []:
        nums = re.findall(r"-?\d+(?:\.\d+)?", str(text))
        sources = [{"column": c, "value": v} for c, v in sorted(cells) if v in nums]
        out.append({"insight": text, "numbers": nums, "sources": sources,
                    "sql": sql, "verified": all(any(v == n for _, v in cells) for n in nums)})
    return out

# --------------------------------------------------------------- security
def apply_row_column_security(columns, rows, role="", policies=None) -> dict:
    """Post-execution enforcement: deny columns, filter rows by policy.

    Policy shape (config): {role: {"deny_columns": ["table.col"|"col"],
    "row_filters": {"col": value|[values]}}}.  Owner/admin unrestricted
    unless a policy explicitly names them.
    """
    policy = (policies or {}).get(role or "", {})
    deny = {str(x).lower().split(".")[-1] for x in policy.get("deny_columns", [])}
    keep = [i for i, c in enumerate(columns) if c.lower() not in deny]
    filters = policy.get("row_filters", {}) or {}
    out = []
    for row in rows:
        ok = True
        for col, allowed in filters.items():
            if col in columns:
                vals = allowed if isinstance(allowed, list) else [allowed]
                if row[columns.index(col)] not in vals: ok = False
        if ok: out.append([row[i] for i in keep])
    return {"columns": [columns[i] for i in keep], "rows": out,
            "denied_columns": [c for c in columns if c.lower() in deny],
            "rows_filtered": len(rows) - len(out), "role": role}

def sql_policy_check(sql, role="", policies=None) -> dict:
    policy = (policies or {}).get(role or "", {})
    denied = [x for x in policy.get("deny_columns", [])
              if re.search(rf"\b{re.escape(str(x).split('.')[-1])}\b", sql or "", re.I)]
    return {"ok": not denied, "denied_columns": denied, "role": role}

# ------------------------------------------------ semantic export / documents
def semantic_export(catalog, glossary=(), metrics=()) -> dict:
    return {"format": "ocientai-semantic", "version": 1,
            "catalog": {"database": catalog.database, "adapter": catalog.adapter,
                        "tables": [_dict(t) for t in catalog.tables],
                        "joins": join_confidence(catalog)},
            "glossary": [_dict(g) for g in glossary],
            "metrics": [_dict(m) for m in metrics],
            "lineage": lineage(catalog, glossary, metrics)}

def semantic_diff(old, new) -> dict:
    return {"glossary": glossary_diff(old.get("glossary", []), new.get("glossary", [])),
            "metrics_added": sorted({m.get("name") for m in new.get("metrics", [])} -
                                    {m.get("name") for m in old.get("metrics", [])}),
            "metrics_removed": sorted({m.get("name") for m in old.get("metrics", [])} -
                                      {m.get("name") for m in new.get("metrics", [])}),
            "tables_added": sorted({t.get("name") for t in new.get("catalog", {}).get("tables", [])} -
                                   {t.get("name") for t in old.get("catalog", {}).get("tables", [])})}

def document_chunks(text, size=800, overlap=100) -> list[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text: return []
    step = max(1, size - overlap)
    return [text[i:i+size] for i in range(0, len(text), step)]

def document_search(query, documents, top_k=5) -> list[dict]:
    from ocientai.services.retrieval import BM25
    chunks = []
    for doc in documents:
        for i, chunk in enumerate(document_chunks(doc.get("text", ""))):
            chunks.append({"document_id": doc.get("id"), "title": doc.get("title", ""),
                           "chunk": i, "text": chunk})
    if not chunks: return []
    scores = BM25([c["text"] for c in chunks]).scores(query)
    return [{**c, "score": round(s, 4)} for s, c in
            sorted(zip(scores, chunks), key=lambda p: -p[0]) if s > 0][:top_k]

# ------------------------------------------------------------- python sandbox
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}

def python_sandbox(expression, columns, rows, enabled=False, max_nodes=100) -> dict:
    """Safe follow-on analysis: whitelisted AST over result rows only.

    No imports, attributes, subscripts into objects, dunders or calls except
    sum/min/max/len/round/abs/avg over a named result column.  Config-gated.
    """
    if not enabled:
        return {"ok": False, "error": "python sandbox disabled in config [improvements]"}
    tree = ast.parse(str(expression), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        return {"ok": False, "error": "expression too large"}
    data = {c: [r[i] for r in rows if i < len(r)] for i, c in enumerate(columns)}
    def ev(node):
        if isinstance(node, ast.Expression): return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in data: return data[node.id]
            raise ValueError(f"unknown column: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            return -ev(node.operand) if isinstance(node.op, ast.USub) else not ev(node.operand)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            return _CMP[type(node.ops[0])](ev(node.left), ev(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = node.func.id; args = [ev(a) for a in node.args]
            nums = [float(x) for x in args[0] if isinstance(x, (int, float))] if args and isinstance(args[0], list) else []
            if fn == "sum": return sum(nums)
            if fn == "avg": return sum(nums)/len(nums) if nums else None
            if fn == "min": return min(nums) if nums else None
            if fn == "max": return max(nums) if nums else None
            if fn == "len": return len(args[0])
            if fn == "round": return round(*args)
            if fn == "abs": return abs(args[0])
        raise ValueError(f"disallowed expression: {type(node).__name__}")
    try:
        return {"ok": True, "result": ev(tree), "expression": expression}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

def benchmark_summary(store) -> dict:
    accuracy = store.accuracy_history(20) if hasattr(store, "accuracy_history") else []
    evals = store.eval_history(20) if hasattr(store, "eval_history") else []
    latest = accuracy[0] if accuracy else {}
    return {"latest_accuracy": latest.get("accuracy"),
            "confident_wrong_rate": latest.get("confident_wrong_rate"),
            "clarify_rate": latest.get("clarify_rate"),
            "accuracy_runs": accuracy, "eval_runs": evals,
            "golden_questions": len(store.golden_questions()) if hasattr(store, "golden_questions") else 0}

def openapi_spec(routes=None) -> dict:
    paths = {}
    for method, path in routes or []:
        paths.setdefault(path, {})[method.lower()] = {
            "summary": f"{method} {path}", "responses": {"200": {"description": "OK"}}}
    return {"openapi": "3.1.0", "info": {"title": "OcientAI API", "version": "1.10.0"},
            "paths": paths}

def embed_widget_html(api_base="/api", title="Ask your data") -> str:
    base = html.escape(api_base, quote=True); label = html.escape(title)
    return (f'<div class="ocientai-widget" data-api="{base}"><h3>{label}</h3>'
            '<input aria-label="Question" placeholder="Ask a question">'
            '<button>Ask</button><pre aria-live="polite"></pre></div>'
            '<script>document.querySelectorAll(".ocientai-widget").forEach(w=>{'
            'w.querySelector("button").onclick=async()=>{const q=w.querySelector("input").value;'
            'const r=await fetch(w.dataset.api+"/chat",{method:"POST",headers:{"Content-Type":"application/json"},'
            'body:JSON.stringify({question:q})});const d=await r.json();'
            'w.querySelector("pre").textContent=d.answer||d.error||"";};});</script>')

def content_hash(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]
