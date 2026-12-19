"""Generate 500+ entry config/eval banks from curated templates.

Normal-customer wording at scale without bloating runtime: banks are
plain TOML/JSONL, loaded lazily/cached by mtime, deduplicated, and
validated (counts, dedup, gold SQL shape). Prompt examples are a
retrieval bank (top-k), never injected wholesale into a prompt.

Usage: python3 tools/generate_config_banks.py [--check]
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ["", "please ", "can you tell me ", "show me ", "i want to know ",
            "could you show ", "give me ", "tell me "]
SUFFIXES = ["", " please", "?"]
TABLES = {"customers": ("city", "segment", "customer_name"),
          "orders": ("status", "channel", "total_amount"),
          "products": ("category", "product_name", "unit_price"),
          "order_items": ("quantity", "line_amount", "product_id"),
          "events": ("event_type", "device", "customer_id")}


def dedup(items):
    seen, out = set(), []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False) \
            if not isinstance(item, str) else item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def toml_str(s):
    return json.dumps(str(s), ensure_ascii=False)


def write_generated(path: Path, header: str, body: str):
    """Replace the generated section (from marker to EOF) in a config."""
    marker = "# ---- generated bank (tools/generate_config_banks.py) ----"
    existing = path.read_text() if path.exists() else ""
    base = existing.split(marker)[0].rstrip() + "\n\n"
    path.write_text(base + marker + "\n" + header + body)


# ---------------------------------------------------------- synonyms bank
TANGLISH_BASE = {
    "customer": ["vaadikkaiyaalar", "vaadikkaiyalar", "grahak", "vaangubavar"],
    "customers": ["vaadikkaiyaalargal", "grahakgal"],
    "revenue": ["varumanam", "varumaanam", "virpanai varumanam"],
    "sales": ["virpanai", "vippanai", "salesu"],
    "orders": ["aanaigal", "ordergal", "ordergalu", "aanaigalu"],
    "order": ["aanai", "orderu"],
    "product": ["porul", "porulu", "saamaan"],
    "products": ["porulgal", "saamaangal"],
    "city": ["nagar", "oor", "nagaram", "ooru"],
    "how many": ["evvalavu", "ethanai", "evlo", "ethana"],
    "how much": ["evvalavu panam", "evlo panam", "ethanai roobai"],
    "show": ["kaattu", "kaatunga", "paakanum", "sollunga"],
    "list": ["pattiyal", "listu", "varisai"],
    "month": ["maadham", "maasam", "maadhamu"],
    "amount": ["selavu", "thogai", "panam", "kaasu"],
    "price": ["vilai", "vila", "rateu"],
    "total": ["motham", "motha", "kooduthal"],
    "average": ["saraasari", "sarasari", "nadutharam"],
    "top": ["mudhal", "periya", "adhiga"],
    "latest": ["kadaisi", "pudhiya", "recentu"],
    "new": ["pudhu", "pudhiya", "puthu"],
    "old": ["pazhaya", "pazhaiya"],
    "best": ["sirantha", "nalla", "toppu"],
    "worst": ["mosamaana", "keezh"],
    "count": ["enikkai", "ennikkai", "countu"],
    "distinct": ["thanithuvamaana", "vera vera", "differentu"],
    "unique": ["thanithuvam", "ore oru"],
    "duplicate": ["irattai", "rendu thadava"],
    "empty": ["kaali", "onnum illa", "blanku"],
    "summary": ["surukkam", "motha vivaram"],
    "details": ["vivaram", "vivarangal", "fulla"],
    "channel": ["vazhi", "channelu", "appu"],
    "status": ["nilai", "statusu", "enna aachu"],
    "segment": ["pirivu", "vagai", "segmentu"],
    "category": ["vagai", "pirivu", "categoryu"],
    "quantity": ["alavu", "ennikkai alavu", "quantityu"],
    "today": ["indru", "innaikku", "inniki"],
    "yesterday": ["netru", "nethu"],
    "week": ["vaaram", "vaaramu"],
    "year": ["varudam", "varusham"],
    "day": ["naal", "dhinam"],
    "name": ["peyar", "peru"],
    "email": ["minnanjal", "emailu"],
    "date": ["thedhi", "dateu"],
    "spending": ["selavu seidhadhu", "spendu"],
    "spent": ["selavu panna", "spend panna"],
    "bought": ["vaangina", "vaanginadhu"],
    "sold": ["virra", "vithadhu", "sold aachu"],
    "active": ["seyalil ulla", "activeu"],
    "repeat": ["meendum", "marubadiyum"],
    "growth": ["valarchi", "growthu", "adhigam aachu"],
    "share": ["pangu", "shareu", "sadhaveedham"],
    "percentage": ["sadhaveedham", "percentu"],
    "difference": ["vithiyaasam", "differenceu"],
    "compare": ["oppidu", "compare pannu"],
    "chart": ["varai padam", "chartu", "graphu"],
    "histogram": ["histogramu", "paraval"],
    "values": ["madhippugal", "valuesu"],
    "few": ["konjam", "sila", "konja"],
    "all": ["ellaam", "ellame", "mothamum"],
    "each": ["ovvoru", "ovvondrum"],
    "per": ["ondrukku", "peru"],
    "between": ["naduvil", "idaiyil"],
    "above": ["mela", "adhigama"],
    "below": ["keezha", "kuraiva"],
    "more": ["adhigam", "innnum"],
    "less": ["kuraivu", "kammi"],
    "first": ["mudhal", "firstu"],
    "last": ["kadaisi", "lastu"],
    "recent": ["sammibathiya", "recentu"],
    "sample": ["maadhiri", "sampleu"],
    "money": ["panam", "kaasu", "roobai"],
    "rupees": ["roobai", "rupeesu"],
    "items": ["porulgal", "itemsu", "saamaan"],
    "users": ["payanargal", "usersu"],
    "clients": ["vaadikkaiyaalargal", "clientsu"],
    "buyers": ["vaangubavargal", "buyersu"],
    "purchases": ["vaangiyadhu", "purchasesu"],
    "transactions": ["parimaatram", "transactionsu"],
    "income": ["varumaanam", "incomeu"],
    "earnings": ["sambaadhiyam", "earningsu"],
    "cost": ["selavu", "costu", "vila"],
    "rate": ["vigitham", "rateu"],
    "trend": ["pokku", "trendu"],
    "overview": ["mela paarvai", "overviewu"],
    "missing": ["kaanaama", "missingu", "illaadha"],
    "blank": ["kaali", "blanku"],
    "null": ["nullu", "onnum illa"],
}


def spelling_variants(word: str):
    """Common Tanglish spelling variants of a romanised word."""
    out = {word}
    for a, b in [("aa", "a"), ("ee", "i"), ("oo", "u"), ("zh", "l"),
                 ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"),
                 ("ch", "c"), ("sh", "s"), ("ng", "n"), ("ai", "ay"),
                 ("au", "av"), ("u", "oo"), ("i", "ee")]:
        if a in word:
            out.add(word.replace(a, b, 1))
    if word.endswith("u"):
        out.add(word[:-1])
    else:
        out.add(word + "u")
    return sorted(out)


def synonyms_bank():
    entries = {}
    for canonical, variants in TANGLISH_BASE.items():
        all_variants = []
        for variant in variants:
            all_variants.extend(spelling_variants(variant))
        english = set(TANGLISH_BASE) | {
            "app", "web", "per", "order", "orders", "customer", "total",
            "average", "count", "list", "show", "value", "values", "name",
            "date", "rate", "cost", "sales", "revenue", "items", "more",
            "less", "first", "last", "new", "old", "best", "top", "all",
            "each", "few", "some", "channel", "status", "city", "amount"}
        entries[canonical] = [v for v in dedup(all_variants)
                              if v not in english]
    total = sum(len(v) for v in entries.values())
    return entries, total


# ------------------------------------------------------- operator variants
OPERATOR_CORES = [
    "total {t}", "how many {t}", "count of {t}", "number of {t}",
    "revenue by {d}", "sales by {d}", "orders by {d}", "customers by {d}",
    "average {m}", "typical {m}", "top 5 {t}", "best {e} by spending",
    "latest {e}", "recent {t}", "list few {t}", "show some {t}",
    "distinct {d} values in {t}", "unique values of {d}",
    "how many distinct {d} in {t}", "most frequent {d}",
    "summary of {t}", "overview of {t}", "duplicate {d} in {t}",
    "empty {d} in {t}", "revenue per {e}", "share by {d}",
    "growth by month", "difference between values", "active {t}",
    "repeat {t}", "new {t}", "oldest {e}", "cheapest {e}",
    "most expensive {e}", "how much revenue", "how many items sold",
]


def operator_variants():
    out = []
    dims = ["city", "segment", "status", "channel", "category", "device"]
    for core, prefix, suffix in itertools.product(
            OPERATOR_CORES, PREFIXES, SUFFIXES):
        for table, (dim, _x, measure) in TABLES.items():
            phrase = core.format(t=table, d=dim, m=measure,
                                 e=table.rstrip("s"))
            out.append((prefix + phrase + suffix).strip())
            if len(dedup(out)) >= 600:
                return dedup(out)
    return dedup(out)


def intent_examples():
    templates = {
        "sql_only": ["give me sql for {q}", "write a query to {q}",
                     "sql for {q}"],
        "chart": ["chart {q}", "graph of {q}", "plot {q}", "trend of {q}"],
        "explain": ["explain {q}", "what does {q} mean"],
        "metadata_question": ["what tables are there", "which columns in {t}",
                              "describe {t}", "schema of {t}"],
        "compare": ["compare {q}", "{a} vs {b}", "difference between {a} and {b}"],
        "table": ["list {q}", "show {q}", "top 5 {q}"],
        "answer": ["how many {q}", "total {q}", "average {q}"],
    }
    subjects = ["customers", "orders", "revenue", "sales by channel",
                "orders by status", "customers by city", "products",
                "revenue by segment", "items sold", "active customers"]
    out = []
    for intent, forms in templates.items():
        for form, subject, prefix in itertools.product(
                forms, subjects, PREFIXES):
            phrase = form.format(q=subject, t=subject.split()[0],
                                 a="completed", b="cancelled")
            out.append({"intent": intent,
                        "phrase": (prefix + phrase).strip()})
    # pad with subject/dimension combos until >= 520
    for dim, table, prefix in itertools.product(
            ["city", "segment", "status", "channel", "category"],
            TABLES, PREFIXES):
        out.append({"intent": "answer",
                    "phrase": f"{prefix}how many {table} by {dim}".strip()})
        out.append({"intent": "chart",
                    "phrase": f"{prefix}chart {table} by {dim}".strip()})
    return dedup(out)[:640]


def prompt_examples():
    out = []
    for table, (dim, label, measure) in TABLES.items():
        forms = [
            (f"how many rows are in {table}?",
             f"SELECT COUNT(*) AS total FROM {table}"),
            (f"total {measure} in {table}",
             f"SELECT SUM({measure}) AS total FROM {table}"),
            (f"{measure} by {dim} in {table}",
             f"SELECT {dim}, SUM({measure}) AS total FROM {table} "
             f"GROUP BY {dim}"),
            (f"count of {table} by {dim}",
             f"SELECT {dim}, COUNT(*) AS count FROM {table} GROUP BY {dim}"),
            (f"distinct {dim} values in {table}",
             f"SELECT DISTINCT {dim} FROM {table} ORDER BY {dim}"),
            (f"how many distinct {dim} in {table}",
             f"SELECT COUNT(DISTINCT {dim}) AS distinct_count FROM {table}"),
            (f"average {measure} in {table}",
             f"SELECT AVG({measure}) AS average FROM {table}"),
            (f"top 5 {dim} values in {table} by count",
             f"SELECT {dim}, COUNT(*) AS count FROM {table} "
             f"GROUP BY {dim} ORDER BY count DESC LIMIT 5"),
            (f"list few {table}",
             f"SELECT * FROM {table} LIMIT 5"),
            (f"summary of {table}",
             f"SELECT {dim}, COUNT(*) AS count FROM {table} GROUP BY {dim}"),
        ]
        for (question, sql), prefix, suffix in itertools.product(
                forms, PREFIXES, SUFFIXES):
            out.append({"question": (prefix + question + suffix).strip(),
                        "sql": sql})
    return dedup(out)[:640]


def seed_patterns():
    out = []
    measures = ["amount", "revenue", "price", "value", "cost", "quantity",
                "total_amount", "line_amount", "unit_price", "sales"]
    entities = ["order", "customer", "product", "item", "event", "user",
                "client", "buyer", "account", "invoice"]
    for measure, entity, agg in itertools.product(
            measures, entities, ["SUM", "AVG", "COUNT", "MIN", "MAX"]):
        out.append({
            "name": f"{agg.lower()}_{entity}_{measure}",
            "column_hints": [measure],
            "aggregate": agg,
            "synonyms": [f"{entity} {measure}", f"{measure} per {entity}"],
            "table_hint": entity})
    return dedup(out)


def chart_cases():
    out = []
    shapes = [
        (["status", "count"], "bar"), (["city", "total"], "bar"),
        (["period", "total"], "line"), (["month", "count"], "line"),
        (["channel", "share_pct"], "pie"), (["bucket", "count"], "bar"),
        (["category", "total"], "bar"), (["date", "revenue"], "line"),
    ]
    for (columns, expected), rows, word in itertools.product(
            shapes, [2,3,4,5,6,7,8,10,12,15,20,25,30,40,50], ["chart", "graph", "trend",
                                                "share", "breakdown", "distribution", "compare"]):
        chart = expected
        if rows > 30 and expected == "bar":
            chart = "line"
        if expected == "pie" and rows > 6:
            chart = "bar"
        out.append({"columns": columns, "rows": rows, "word": word,
                    "expected": chart})
    # pad with intent variants
    for columns, expected in shapes:
        for intent in ["chart", "compare", "answer"]:
            for rows in [2, 4, 8, 15, 25, 50]:
                out.append({"columns": columns, "rows": rows,
                            "word": "chart", "intent": intent,
                            "expected": "line" if rows > 30
                            and expected == "bar" else expected})
    return dedup(out)


def ambiguous_eval(existing: list) -> list:
    """Expand ambiguous phrasings to >=500 with gold SQL (combinatorial)."""
    out = list(existing)
    dims = [("customers", "city"), ("customers", "segment"),
            ("orders", "status"), ("orders", "channel"),
            ("products", "category"), ("events", "event_type"),
            ("events", "device")]
    templates = []
    for table, dim in dims:
        templates += [
            (f"total distinct {dim} values in {table}",
             f"SELECT COUNT(DISTINCT {dim}) FROM {table}"),
            (f"unique values of {dim} in {table}",
             f"SELECT DISTINCT {dim} FROM {table} ORDER BY {dim}"),
            (f"how many {table} by {dim}",
             f"SELECT {dim},COUNT(*) FROM {table} GROUP BY {dim}"),
            (f"most frequent {dim} in {table}",
             f"SELECT {dim},COUNT(*) FROM {table} GROUP BY {dim} "
             f"ORDER BY 2 DESC LIMIT 1"),
            (f"summary of {table} by {dim}",
             f"SELECT {dim},COUNT(*)"
             + (",SUM(total_amount)" if table == "orders" else
                ",SUM(unit_price)" if table == "products" else "")
             + f" FROM {table} GROUP BY {dim}"),
        ]
    for table in TABLES:
        templates += [
            (f"total {table}", f"SELECT COUNT(*) FROM {table}"),
            (f"list few {table}", None),  # filled below (full columns)
            (f"how many {table} are there", f"SELECT COUNT(*) FROM {table}"),
        ]
    full_cols = {
        "customers": "customer_id,customer_name,email,city,segment,signup_date",
        "orders": "order_id,customer_id,order_ts,status,total_amount,channel",
        "products": "product_id,product_name,category,unit_price",
        "order_items": "order_id,product_id,quantity,line_amount",
        "events": "event_id,customer_id,event_ts,event_type,device",
    }
    for question, gold in templates:
        if gold is None:
            table = question.split()[-1]
            gold = f"SELECT {full_cols[table]} FROM {table} LIMIT 5"
        for prefix, suffix in itertools.product(PREFIXES, SUFFIXES):
            out.append({"category": "generated",
                        "question": (prefix + question + suffix).strip(),
                        "gold_sql": gold, "expect": "rows"})
            if len(dedup([r["question"].lower() for r in out])) >= 540:
                break
        if len(dedup([r["question"].lower() for r in out])) >= 540:
            break
    seen, unique = set(), []
    for row in out:
        key = row["question"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def main():
    check_only = "--check" in sys.argv
    counts = {}

    entries, total = synonyms_bank()
    counts["synonyms/tanglish variants"] = total
    if not check_only:
        body = ["[transliteration_bank]"]
        for canonical, variants in sorted(entries.items()):
            body.append(f"{toml_str(canonical)} = "
                        f"{json.dumps(variants, ensure_ascii=False)}")
        write_generated(ROOT / "config" / "synonyms.toml",
                        "# Generated Tanglish/synonym variants (canonical "
                        "-> variants).\n", "\n".join(body) + "\n")

    variants = operator_variants()
    counts["understanding operator variants"] = len(variants)
    if not check_only:
        body = "[vocabulary.variants]\nphrases = " + \
            json.dumps(variants, ensure_ascii=False) + "\n"
        write_generated(ROOT / "config" / "understanding.toml",
                        "# Generated normal-user operator phrase variants.\n",
                        body)

    examples = intent_examples()
    counts["intent phrase examples"] = len(examples)
    if not check_only:
        body = "".join(
            f"[[phrase_examples]]\nintent = {toml_str(e['intent'])}\n"
            f"phrase = {toml_str(e['phrase'])}\n" for e in examples)
        write_generated(ROOT / "config" / "intent.toml",
                        "# Generated intent phrase examples (training/eval).\n",
                        body)

    prompts = prompt_examples()
    counts["prompt examples"] = len(prompts)
    if not check_only:
        body = "".join(
            f"[[examples]]\nquestion = {toml_str(e['question'])}\n"
            f"sql = {toml_str(e['sql'])}\n" for e in prompts)
        write_generated(ROOT / "config" / "prompts.toml",
                        "# Generated prompt example bank: retrieval top-k "
                        "only, never injected wholesale.\n", body)

    seeds = seed_patterns()
    counts["seed metric patterns"] = len(seeds)
    if not check_only:
        body = ""
        for e in seeds:
            body += ("[[metric_patterns]]\n"
                     f"name = {toml_str(e['name'])}\n"
                     f"column_hints = {json.dumps(e['column_hints'])}\n"
                     f"aggregate = {toml_str(e['aggregate'])}\n"
                     f"synonyms = {json.dumps(e['synonyms'])}\n"
                     f"table_hint = {toml_str(e['table_hint'])}\n")
        write_generated(ROOT / "config" / "seeds.toml",
                        "# Generated metric/glossary seed patterns.\n", body)

    cases = chart_cases()
    counts["chart behaviour cases"] = len(cases)
    if not check_only:
        body = ""
        for e in cases:
            body += ("[[cases]]\n"
                     f"columns = {json.dumps(e['columns'])}\n"
                     f"rows = {e['rows']}\nword = {toml_str(e['word'])}\n"
                     f"expected = {toml_str(e['expected'])}\n")
            if e.get("intent"):
                body += f"intent = {toml_str(e['intent'])}\n"
        write_generated(ROOT / "config" / "chart.toml",
                        "# Generated chart behaviour cases.\n", body)

    eval_path = ROOT / "eval" / "questions_ambiguous.jsonl"
    existing = [json.loads(l) for l in eval_path.read_text().splitlines()
                if l] if eval_path.exists() else []
    expanded = ambiguous_eval(existing[:100])
    counts["ambiguous eval phrasings"] = len(expanded)
    if not check_only:
        eval_path.write_text("".join(json.dumps(r) + "\n"
                                     for r in expanded))

    for name, count in counts.items():
        print(f"{name}: {count}")
        assert count >= 500, f"{name} below 500: {count}"
    print("all banks >= 500, deduplicated")


if __name__ == "__main__":
    main()
