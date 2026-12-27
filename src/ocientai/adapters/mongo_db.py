"""MongoDB adapter: schema inference by sampling + SQL-subset translation.

MongoDB has no fixed schema, so Run Metadata samples documents per
collection and infers fields (including nested dot-paths), types and
nullability into the same Catalog model every other adapter produces —
profiling, glossary, retrieval and chat then work unchanged.

Execution is read-only: the LLM still writes SQL (one prompt format for
every DB), and a common subset — SELECT cols/COUNT/SUM/AVG/MIN/MAX,
WHERE col op value [AND ...], GROUP BY, ORDER BY, LIMIT — is translated
to an aggregation pipeline. A raw JSON pipeline is also accepted if every
stage is on the read-only allow-list ($out/$merge etc. are rejected).

Driver: pymongo (pip install ocientai[mongodb]); URI from OA_DB_DSN,
database from OA_DB_NAME or the URI. Not live-tested (no server in dev);
covered by fake-client unit tests.
"""
import json
import os
import re
from collections import Counter

from ocientai.domain.catalog import Catalog, Column, Table
from ocientai.core.util import env_get, env_get_name

READONLY_STAGES = {"$match", "$group", "$sort", "$limit", "$skip",
                   "$project", "$count", "$unwind", "$lookup", "$addFields"}
from ocientai.services.tuning import tune as _tune

SAMPLE_DOCS = _tune("adapters", "mongo_sample_documents", 500)
DISTINCT_CAP = _tune("adapters", "mongo_distinct_cap", 500)


def _type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        inner = _type_name(value[0]) if value else "mixed"
        return f"array<{inner}>"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__          # ObjectId, datetime, Decimal128, ...


def _flatten(doc: dict, prefix: str = "") -> dict:
    """Nested documents become dot-path fields: address.city, etc."""
    out = {}
    for key, value in doc.items():
        path = f"{prefix}{key}"
        out[path] = value
        if isinstance(value, dict):
            out.update(_flatten(value, path + "."))
    return out


def infer_columns(docs: list[dict]) -> list[Column]:
    """Fields/types/nullability from sampled documents (order = first seen)."""
    seen: dict[str, dict] = {}
    for doc in docs:
        flat = _flatten(doc)
        for path, value in flat.items():
            info = seen.setdefault(path, {"types": Counter(), "present": 0})
            info["present"] += 1
            if value is not None:
                info["types"][_type_name(value)] += 1
    columns = []
    for path, info in seen.items():
        types = [t for t, _ in info["types"].most_common()]
        columns.append(Column(
            name=path,
            data_type="|".join(types) if types else "null",
            nullable=info["present"] < len(docs),
            is_primary_key=(path == "_id")))
    return columns


# --- SQL subset -> aggregation pipeline -------------------------------------
_AGG = {"COUNT": "$sum", "SUM": "$sum", "AVG": "$avg", "MIN": "$min", "MAX": "$max"}
_OPS = {"=": "$eq", "!=": "$ne", "<>": "$ne", ">": "$gt", ">=": "$gte",
        "<": "$lt", "<=": "$lte"}


def _literal(raw: str):
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1].replace("''", "'")
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if raw.lower() == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def translate_sql(sql: str) -> tuple[str, list[dict]]:
    """Translate the supported SQL subset to (collection, pipeline)."""
    text = sql.strip().rstrip(";")
    m = re.match(r"(?is)SELECT\s+(.+?)\s+FROM\s+([\w.]+)(.*)$", text)
    if not m:
        raise ValueError("unsupported MongoDB query: expected SELECT ... FROM <collection>")
    select_part, collection, rest = m.group(1), m.group(2).split(".")[-1], m.group(3)
    pipeline: list[dict] = []

    where = re.search(r"(?is)\bWHERE\b(.+?)(?=\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|$)", rest)
    if where:
        match = {}
        for cond in re.split(r"(?i)\s+AND\s+", where.group(1).strip()):
            cm = re.match(r"([\w.]+)\s*(>=|<=|<>|!=|=|>|<)\s*(.+)$", cond.strip())
            if not cm:
                raise ValueError(f"unsupported WHERE condition: {cond}")
            field, op, raw = cm.groups()
            match[field] = _literal(raw) if op == "=" else {_OPS[op]: _literal(raw)}
        pipeline.append({"$match": match})

    group_by = re.search(r"(?is)\bGROUP\s+BY\s+([\w.,\s]+?)(?=\bORDER\s+BY\b|\bLIMIT\b|$)", rest)
    items = [i.strip() for i in select_part.split(",")]
    aggregates, plain = [], []
    for item in items:
        am = re.match(r"(?i)(COUNT|SUM|AVG|MIN|MAX)\s*\(\s*([\w.*]+)\s*\)"
                      r"(?:\s+(?:AS\s+)?(\w+))?$", item)
        if am:
            func, field, alias = am.groups()
            alias = alias or func.lower()
            expr = 1 if field == "*" else f"${field}"
            aggregates.append((alias, {_AGG[func.upper()]: expr}))
        else:
            plain.append(re.sub(r"(?i)\s+(AS\s+)?\w+$", "", item).strip()
                         if re.search(r"(?i)\sAS\s", item) else item)
    if group_by or aggregates:
        keys = [k.strip() for k in group_by.group(1).split(",")] if group_by else []
        group = {"_id": (f"${keys[0]}" if len(keys) == 1 else
                         {k: f"${k}" for k in keys} if keys else None)}
        group.update(dict(aggregates))
        pipeline.append({"$group": group})
        project = {"_id": 0}
        for k in keys:
            project[k] = f"$_id.{k}" if len(keys) > 1 else "$_id"
        for alias, _ in aggregates:
            project[alias] = 1
        pipeline.append({"$project": project})
    elif plain and plain != ["*"]:
        pipeline.append({"$project": {f: 1 for f in plain}})

    order = re.search(r"(?is)\bORDER\s+BY\s+([\w.]+)(\s+(ASC|DESC))?", rest)
    if order:
        pipeline.append({"$sort": {order.group(1):
                                   -1 if (order.group(3) or "").upper() == "DESC" else 1}})
    limit = re.search(r"(?i)\bLIMIT\s+(\d+)", rest)
    if limit:
        pipeline.append({"$limit": int(limit.group(1))})
    return collection, pipeline


def validate_pipeline(pipeline) -> list[dict]:
    if not isinstance(pipeline, list) or not pipeline:
        raise ValueError("pipeline must be a non-empty JSON array of stages")
    for stage in pipeline:
        if not isinstance(stage, dict) or len(stage) != 1:
            raise ValueError("each pipeline stage must be a single-key object")
        name = next(iter(stage))
        if name not in READONLY_STAGES:
            raise ValueError(f"stage {name} is not read-only / not allowed")
    return pipeline


class MongoAdapter:
    name = "mongodb"
    dialect = "mongodb"

    def __init__(self, dsn_env: str = "OA_DB_DSN", database: str = "",
                 connect=None, sample_docs: int = SAMPLE_DOCS):
        self.dsn_env = dsn_env
        self.database = database or env_get("DB_NAME", "")
        self._connect_override = connect     # injectable fake client for tests
        self.sample_docs = sample_docs

    def _db(self):
        if self._connect_override is not None:
            return self._connect_override()
        dsn = env_get_name(self.dsn_env)
        if not dsn:
            raise RuntimeError(f"set {self.dsn_env} to connect to mongodb "
                               "(install driver: pip install ocientai[mongodb])")
        from pymongo import MongoClient
        client = MongoClient(dsn, serverSelectionTimeoutMS=_tune("adapters", "mongo_server_selection_timeout_ms", 5000))
        return client[self.database] if self.database else client.get_default_database()

    def _sample(self, collection, limit: int) -> list[dict]:
        try:
            return list(collection.aggregate(
                [{"$sample": {"size": limit}}]))
        except Exception:
            return list(collection.find().limit(limit))

    # --- catalog / profiling ---
    def fetch_catalog(self) -> Catalog:
        db = self._db()
        catalog = Catalog(database=self.database, adapter=self.name)
        for name in sorted(db.list_collection_names()):
            if name.startswith("system."):
                continue
            docs = self._sample(db[name], self.sample_docs)
            table = Table(name=name, schema=self.database or "mongodb",
                          kind="collection",
                          comment=f"MongoDB collection (schema inferred from "
                                  f"{len(docs)} sampled documents)")
            table.columns = infer_columns(docs)
            try:
                table.row_count = db[name].estimated_document_count()
            except Exception:
                table.row_count = None
            catalog.tables.append(table)
        return catalog

    def explain(self, sql: str) -> str:
        """Contract parity with SQL adapters: MongoDB has no SQL
        EXPLAIN here; describe the read-only pipeline instead."""
        return ("MongoDB read-only aggregation pipeline "
                f"(no writes permitted): {str(sql)[:200]}")

    def profile_table(self, table: str, sample_rows: int,
                      columns: list[str] | None = None) -> dict:
        db = self._db()
        collection = db[table]
        try:
            total = collection.estimated_document_count()
        except Exception:
            total = collection.count_documents({})
        docs = self._sample(collection, min(sample_rows, _tune("adapters", "mongo_sample_cap", 5000)))
        flat_docs = [_flatten(d) for d in docs]
        names = columns or [c.name for c in infer_columns(docs)]
        profile = {"row_count": total, "sampled": total > len(docs),
                   "sample_size": len(docs), "columns": {}}
        for col in names:
            values = [d[col] for d in flat_docs if d.get(col) is not None]
            hashable = [v for v in values if isinstance(v, (str, int, float, bool))]
            distinct = list(dict.fromkeys(hashable))
            numeric = [v for v in values if isinstance(v, (int, float))
                       and not isinstance(v, bool)]
            profile["columns"][col] = {
                "distinct_count": len(distinct), "distinct_approx": total > len(docs),
                "null_pct": round(100.0 * (len(docs) - len(values)) / len(docs), 2)
                            if docs else 0.0,
                "min_value": min(numeric) if numeric else None,
                "max_value": max(numeric) if numeric else None,
                "distinct_values": distinct[:DISTINCT_CAP],
                "sample_values": distinct[:5]}
        return profile

    # --- execution (read-only) ---
    def execute_readonly(self, sql: str, row_limit: int, timeout_seconds: int,
                         byte_limit: int | None = None):
        db = self._db()
        text = sql.strip()
        if text.startswith("["):            # raw JSON pipeline: {"collection":..} no—
            raise ValueError("prefix a JSON pipeline with the collection: "
                             "collection:[{...}, ...]")
        if ":[" in text and not re.match(r"(?i)select\b", text):
            collection, _, raw = text.partition(":")
            pipeline = validate_pipeline(json.loads(raw))
            collection = collection.strip()
        else:
            collection, pipeline = translate_sql(text)
            validate_pipeline(pipeline)
        # clamp any existing $limit (huge-limit bypass class), else add
        clamped = False
        for stage in pipeline:
            if isinstance(stage, dict) and "$limit" in stage:
                stage["$limit"] = max(1, min(int(stage["$limit"]), int(row_limit)))
                clamped = True
        if not clamped:
            pipeline.append({"$limit": int(row_limit)})
        from ocientai.services.result_budget import collect_rows
        cursor = db[collection].aggregate(
            pipeline, maxTimeMS=int(timeout_seconds) * 1000 if timeout_seconds else None)
        docs, _trunc = collect_rows(
            (dict(d) for d in cursor), row_limit, byte_limit)
        columns: list[str] = []
        for doc in docs:
            for key in doc:
                if key not in columns:
                    columns.append(key)
        rows = [tuple(_flatten(doc).get(c) if not isinstance(doc.get(c), (dict, list))
                      else json.dumps(doc.get(c), default=str) for c in columns)
                for doc in docs[:row_limit]]
        return columns, rows
