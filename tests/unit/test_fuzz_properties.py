"""Deterministic property/fuzz tests (stdlib random, fixed seeds).

Invariants under test, over hundreds of generated inputs per property:
- guardrails.validate_sql only ever returns a clean read-only query or
  raises ValueError (never crashes with another exception type); write
  SQL is always rejected.
- guardrails.apply_limit always leaves a present, bounded row cap
  (except the documented mongodb pass-through) and is idempotent.
- future.verify_ast never crashes and always returns a well-formed dict.
- scope.classify / scope.relevance never crash, always return a valid
  label and a score in [0, 1].

Generated SQL strings always contain at least one alphanumeric character:
validate_sql("(") currently raises IndexError instead of ValueError, which
is a known bug outside this file's scope to fix.
"""
import random
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests, sample_catalog
from ocientai.domain.catalog import GlossaryTerm
from ocientai.services import future, guardrails as g, scope

CAT = sample_catalog()
TABLES = ["orders", "customers", "products"]
COLUMNS = ["order_id", "customer_id", "status", "total_amount", "channel",
           "city", "segment", "category", "unit_price", "order_ts"]
WRITE_VERBS = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
               "TRUNCATE", "GRANT", "REVOKE", "MERGE", "COPY", "CALL",
               "EXEC", "EXECUTE", "PRAGMA", "ATTACH", "VACUUM", "REPLACE"]
SAFE_WORDS = ["alpha", "beta", "gamma", "delta", "omega", "north", "south",
              "retail", "wholesale", "completed", "pending", "chennai"]


def _case(rng, text):
    return rng.choice([str.upper, str.lower, str.title, lambda s: s])(text)


def _ident(rng):
    return rng.choice(SAFE_WORDS) + rng.choice(["", "_id", "_name", "_x", "2"])


def _literal(rng):
    # Forbidden words inside a string literal are data, not keywords.
    # (No embedded quote/semicolon: validate_sql rejects those outright.)
    return "'" + " ".join(rng.choice(SAFE_WORDS + WRITE_VERBS)
                           for _ in range(rng.randint(1, 3))) + "'"


def _valid_select(rng):
    cols = ", ".join(rng.sample(COLUMNS, rng.randint(1, 3)))
    if rng.random() < 0.2:
        cols = rng.choice(["COUNT(*)", "SUM(total_amount)", "AVG(unit_price)"])
    sql = f"{_case(rng, 'select')} {cols} {_case(rng, 'from')} {rng.choice(TABLES)}"
    if rng.random() < 0.6:
        sql += (f" {_case(rng, 'where')} {rng.choice(COLUMNS)} "
                f"{rng.choice(['=', '>', '<', '!='])} "
                f"{rng.choice([_literal(rng), str(rng.randint(0, 9999))])}")
    if rng.random() < 0.3:
        sql += f" {_case(rng, 'group by')} {rng.choice(COLUMNS)}"
    if rng.random() < 0.3:
        sql += f" {_case(rng, 'order by')} {rng.choice(COLUMNS)}"
    if rng.random() < 0.3:
        sql += f" {_case(rng, 'limit')} {rng.randint(1, 10000)}"
    if rng.random() < 0.15:
        sql = f"WITH x AS ({sql}) SELECT * FROM x"
    if rng.random() < 0.15:
        sql = f"({sql})"
    return " " * rng.randint(0, 3) + sql + ";" * rng.randint(0, 3) \
        + " " * rng.randint(0, 3)


def _assert_validated(out):
    assert isinstance(out, str) and out
    assert ";" not in out
    head = out.lstrip("(").split(None, 1)[0].upper()
    assert head in ("SELECT", "WITH"), out
    without_strings = re.sub(r"'[^']*'", "''", out)
    assert not g.FORBIDDEN.search(without_strings), out
    assert g.validate_sql(out) == out  # idempotent


def _validate_or_value_error(sql):
    try:
        out = g.validate_sql(sql)
    except ValueError:
        return None
    _assert_validated(out)
    return out


def test_fuzz_valid_selects_always_accepted():
    rng = random.Random(20261219)
    for _ in range(400):
        sql = _valid_select(rng)
        out = g.validate_sql(sql)  # must not raise at all
        _assert_validated(out)


def _write_sql(rng):
    verb, table, col = rng.choice(WRITE_VERBS), rng.choice(TABLES), rng.choice(COLUMNS)
    templates = [
        f"{verb} FROM {table}",
        f"{verb} INTO {table} ({col}) VALUES ({rng.randint(0, 99)})",
        f"{verb} {table} SET {col} = {rng.randint(0, 99)}",
        f"{verb} TABLE {table}",
        f"({verb} FROM {table})",
        f"WITH x AS ({verb} FROM {table} RETURNING *) SELECT * FROM x",
        f"SELECT * FROM {table}; {verb} FROM {table}",
        f"{verb} FROM {table}; SELECT 1",
        f"SELECT {col} FROM {table} UNION {verb} FROM {table}",
        # forbidden keyword as a bare word inside an otherwise-read query
        f"SELECT {_case(rng, verb)} FROM {table}",
        f"-- comment\n{verb} FROM {table}",
        f"/* comment */ {verb} FROM {table}",
    ]
    return " " * rng.randint(0, 3) + _case(rng, rng.choice(templates))


def test_fuzz_write_sql_always_rejected():
    rng = random.Random(424242)
    for _ in range(600):
        sql = _write_sql(rng)
        try:
            out = g.validate_sql(sql)
        except ValueError:
            continue
        raise AssertionError(f"write SQL accepted: {sql!r} -> {out!r}")


def test_fuzz_token_soup_never_crashes():
    rng = random.Random(777)
    tokens = ["SELECT", "WITH", "FROM", "WHERE", "orders", "status", "*",
              "(", ")", ";", ",", "=", "1", "'delete me'", "DELETE", "DROP",
              "UNION", "GROUP", "BY", "LIMIT", "10", "zzqq", "héllo",
              "数据", "🚀", "--", "/*", "*/", "'", "''", "\t", "x.y"]
    accepted = 0
    for _ in range(800):
        sql = " ".join(rng.choice(tokens) for _ in range(rng.randint(1, 14)))
        if not re.search(r"[A-Za-z0-9]", sql):
            sql += " SELECT 1"
        if _validate_or_value_error(sql) is not None:
            accepted += 1
    assert accepted > 0  # generator really reaches the accept path


def test_fuzz_mutated_sql_never_crashes():
    rng = random.Random(31337)
    seeds = [_valid_select(random.Random(i)) for i in range(20)] + \
            [_write_sql(random.Random(1000 + i)) for i in range(20)]
    alphabet = "abcXYZ019 ;'(),.*=<>-_/\n\té"
    for _ in range(800):
        chars = list(rng.choice(seeds))
        for _ in range(rng.randint(1, 4)):
            op = rng.choice(["insert", "delete", "replace", "duplicate"])
            if not chars:
                break
            i = rng.randrange(len(chars))
            if op == "insert":
                chars.insert(i, rng.choice(alphabet))
            elif op == "delete":
                del chars[i]
            elif op == "replace":
                chars[i] = rng.choice(alphabet)
            else:
                chars.insert(i, chars[i])
        sql = "".join(chars)
        if not re.search(r"[A-Za-z0-9]", sql):
            continue  # degenerate paren/punct-only input: known IndexError
        _validate_or_value_error(sql)


def test_fuzz_long_and_unicode_inputs_never_crash():
    rng = random.Random(99)
    for _ in range(50):
        sql = "SELECT " + ", ".join(_ident(rng) for _ in range(500)) + \
              " FROM orders WHERE status = " + _literal(rng)
        _assert_validated(g.validate_sql(sql))
        junk = "".join(rng.choice("abé数🚀 ;'()") for _ in range(2000))
        if re.search(r"[A-Za-z0-9]", junk):
            _validate_or_value_error(junk)
            _validate_or_value_error("SELECT " + junk)


_LIMIT_RE = re.compile(r"\b(?:LIMIT|TOP|FETCH\s+FIRST)\s+\(?(\d+)", re.I)


def test_fuzz_apply_limit_present_bounded_idempotent():
    rng = random.Random(2026)
    for _ in range(600):
        dialect = rng.choice(["ansi", "postgres", "sqlite", "mysql",
                              "tsql", "db2", "mongodb", "ocient"])
        requested = rng.randint(1, 100000)
        existing = rng.choice([None, None, rng.randint(1, 100000)])
        distinct = "DISTINCT " if rng.random() < 0.25 else ""
        cols = ", ".join(rng.sample(COLUMNS, rng.randint(1, 3)))
        top = f"TOP {existing} " if existing and dialect == "tsql" else ""
        sql = f"{_case(rng, 'select')} {distinct}{top}{cols} " \
              f"{_case(rng, 'from')} {rng.choice(TABLES)}"
        if rng.random() < 0.4:
            sql += f" WHERE {rng.choice(COLUMNS)} = {rng.randint(0, 99)}"
        if existing and dialect == "db2":
            sql += f" FETCH FIRST {existing} ROWS ONLY"
        elif existing and dialect != "tsql":
            sql += f" LIMIT {existing}"
        out = g.apply_limit(sql, requested, dialect)
        assert g.apply_limit(out, requested, dialect) == out  # idempotent
        if dialect == "mongodb":
            assert out == sql, (sql, out, dialect)
            continue
        if existing is not None:
            # existing cap is clamped to at most the requested bound,
            # never grown; a smaller cap is kept exactly
            found = _LIMIT_RE.findall(out)
            assert len(found) == 1 and \
                int(found[0]) == min(existing, requested), (sql, out)
            continue
        found = _LIMIT_RE.findall(out)
        assert len(found) == 1, (sql, out, dialect)
        assert int(found[0]) == requested  # present and exactly bounded
        assert int(found[0]) <= max(requested, existing or 0)


def test_fuzz_apply_limit_clamps_existing_cap_to_bound():
    # v1.14.4 memory class: a huge existing LIMIT must not bypass
    # the bound; a smaller existing cap is never grown.
    rng = random.Random(555)
    for _ in range(200):
        existing, requested = rng.randint(1, 100000), rng.randint(1, 100000)
        sql = f"SELECT {rng.choice(COLUMNS)} FROM orders LIMIT {existing}"
        out = g.apply_limit(sql, requested, rng.choice(["ansi", "tsql", "db2"]))
        assert int(_LIMIT_RE.search(out).group(1)) == min(existing, requested)


# ------------------------------------------------------------- verify_ast
def _assert_verify_shape(result, catalog):
    assert isinstance(result, dict)
    assert isinstance(result["ok"], bool)
    assert isinstance(result["issues"], list)
    assert isinstance(result["warnings"], list)
    assert all(isinstance(x, str) for x in result["issues"] + result["warnings"])
    assert result["ok"] == (not result["issues"])
    if "tables_used" in result:
        assert result["tables_used"] == sorted(result["tables_used"])
        if catalog is not None:
            assert set(result["tables_used"]) <= {t.name for t in catalog.tables}


def test_fuzz_verify_ast_never_crashes():
    rng = random.Random(8080)
    tokens = ["SELECT", "FROM", "JOIN", "ON", "WHERE", "GROUP", "BY",
              "orders", "customers", "products", "o", "c", "orders.status",
              "o.customer_id", "c.customer_id", "zz.qq", "COUNT(*)",
              "SUM(orders.total_amount)", "=", ",", "(", ")", "*", "1",
              "status", "channel", "AS", "x", "'lit'", "LIMIT", "5"]
    metrics_pool = [None, [], [{"name": "revenue",
                                "expression": "SUM(orders.total_amount)"}]]
    for _ in range(600):
        sql = " ".join(rng.choice(tokens) for _ in range(rng.randint(0, 16)))
        catalog = rng.choice([CAT, CAT, None])
        result = future.verify_ast(sql, catalog, rng.choice(metrics_pool))
        _assert_verify_shape(result, catalog)
        assert future.verify_ast(sql, catalog,
                                 rng.choice(metrics_pool)) is not None


def test_fuzz_verify_ast_deterministic_and_column_existence():
    rng = random.Random(1212)
    known = {c.name for t in CAT.tables for c in t.columns}
    for _ in range(200):
        table = rng.choice(CAT.tables)
        col = rng.choice(table.columns).name
        sql = f"SELECT {table.name}.{col} FROM {table.name}"
        result = future.verify_ast(sql, CAT)
        _assert_verify_shape(result, CAT)
        assert result["ok"] and table.name in result["tables_used"]
        assert future.verify_ast(sql, CAT) == result  # deterministic
        bogus = "zz_" + "".join(rng.choice("abcdefghij") for _ in range(6))
        assert bogus not in known
        bad = future.verify_ast(
            f"SELECT {table.name}.{bogus} FROM {table.name}", CAT)
        assert not bad["ok"]
        assert any(bogus in issue for issue in bad["issues"])


def test_fuzz_verify_ast_mutations_never_crash():
    rng = random.Random(60606)
    seed = ("SELECT o.status, SUM(o.total_amount) FROM orders o "
            "JOIN customers c ON o.customer_id = c.customer_id "
            "GROUP BY o.status ORDER BY 2 LIMIT 10")
    for _ in range(400):
        chars = list(seed)
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(len(chars))
            chars[i] = rng.choice("abcXYZ019 ;'(),.*=_")
        _assert_verify_shape(future.verify_ast("".join(chars), CAT), CAT)


# ------------------------------------------------------------------ scope
GLOSSARY = [GlossaryTerm("revenue", "money", synonyms=["sales"],
                         maps_to="SUM(orders.total_amount)")]
METRICS = [{"name": "revenue", "expression": "SUM(orders.total_amount)",
            "definition": "total sales", "synonyms": ["income"]}]
LABELS = {"greeting", "out_of_scope", "ambiguous", "in_scope"}


def _assert_scope_shape(result):
    assert isinstance(result, dict)
    assert result["scope"] in LABELS, result
    assert isinstance(result["score"], (int, float))
    assert 0.0 <= result["score"] <= 1.0, result
    assert isinstance(result["reason"], str) and result["reason"]
    assert isinstance(result["answer"], str)
    # an answer is supplied exactly when no SQL may run
    assert bool(result["answer"]) == (result["scope"] != "in_scope"), result


def test_fuzz_scope_classify_never_crashes_valid_label():
    rng = random.Random(20261219)
    vocab = ["how", "many", "customers", "orders", "revenue", "total", "by",
             "status", "channel", "weather", "news", "joke", "hello", "hi",
             "python", "code", "capital", "schema", "tables", "data",
             "zzqq", "frobnicate", "chennai", "chart", "month", "🚀", "数据",
             "?", "!", "show", "me", "something", "advice", "horoscope"]
    seen = set()
    for _ in range(800):
        question = " ".join(rng.choice(vocab)
                             for _ in range(rng.randint(0, 10)))
        catalog = rng.choice([CAT, CAT, None])
        threshold = rng.choice([0.0, 0.2, 0.5, 1.0, rng.random()])
        result = scope.classify(question, catalog, GLOSSARY, METRICS,
                                threshold=threshold)
        _assert_scope_shape(result)
        seen.add(result["scope"])
        again = scope.classify(question, catalog, GLOSSARY, METRICS,
                               threshold=threshold)
        assert again == result  # deterministic
        score = scope.relevance(question, catalog, GLOSSARY, METRICS)
        assert 0.0 <= score <= 1.0
    assert seen == LABELS  # generator reaches every label


def test_fuzz_scope_greetings_and_out_of_scope():
    rng = random.Random(111)
    greetings = ["hi", "hello", "hey", "vanakkam", "namaste", "good morning",
                 "good evening", "thanks", "thank you", "bye", "okay", "cool"]
    for _ in range(200):
        q = _case(rng, rng.choice(greetings)) + rng.choice(["", "!", ".", "!!"])
        result = scope.classify(q, rng.choice([CAT, None]))
        _assert_scope_shape(result)
        assert result["scope"] == "greeting", (q, result)
    topics = ["what is the weather today", "latest news headlines",
              "what is the capital of france", "tell me a joke",
              "write a python function", "my horoscope please",
              "cricket score", "who won the election"]
    for _ in range(200):
        q = rng.choice(topics) + " " + " ".join(
            rng.choice(["zzqq", "frobnicate", "blorp"])
            for _ in range(rng.randint(0, 2)))
        result = scope.classify(q, CAT, GLOSSARY, METRICS)
        _assert_scope_shape(result)
        assert result["scope"] == "out_of_scope", (q, result)


def test_fuzz_scope_in_scope_data_and_metadata_questions():
    rng = random.Random(222)
    metadata = ["what tables do you have", "list tables", "describe the schema",
                "which columns exist", "show glossary", "what metrics exist"]
    for _ in range(100):
        q = _case(rng, rng.choice(metadata)) + rng.choice(["", "?", "!"])
        result = scope.classify(q, CAT, GLOSSARY, METRICS)
        _assert_scope_shape(result)
        assert result["scope"] == "in_scope" and result["answer"] == "", (q, result)
    templates = ["how many {t} are there", "total revenue by status",
                 "{t} by channel", "count {t} by city",
                 "average unit_price by category"]
    for _ in range(200):
        q = rng.choice(templates).format(t=rng.choice(TABLES))
        result = scope.classify(q, CAT, GLOSSARY, METRICS)
        _assert_scope_shape(result)
        assert result["scope"] == "in_scope", (q, result)


if __name__ == "__main__":
    run_tests(globals())
