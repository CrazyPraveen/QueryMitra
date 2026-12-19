#!/usr/bin/env python3
"""New-DB proof: completely different synthetic schema (hospital +
education), generated fresh. Run All, then combinatorial scenario
questions built from THAT catalog (no sample-schema names anywhere),
conversation follow-up/correction sequences, and synth/DPO export
from the new schema. Proves zero sample-schema assumptions."""
import itertools
import json
import random
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))
from _oa_helpers import make_config  # noqa: E402
from run_questions_100 import score  # noqa: E402


def create_hospital_education_db(path: str) -> str:
    rng = random.Random(7)
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE patients (patient_id INTEGER PRIMARY KEY,
      patient_name TEXT, ward TEXT, diagnosis TEXT,
      admission_date TEXT, bill_amount REAL);
    CREATE TABLE doctors (doctor_id INTEGER PRIMARY KEY,
      doctor_name TEXT, department TEXT, experience_years INTEGER);
    CREATE TABLE appointments (appointment_id INTEGER PRIMARY KEY,
      patient_id INTEGER, doctor_id INTEGER, visit_type TEXT,
      appointment_ts TEXT, fee_amount REAL);
    CREATE TABLE students (student_id INTEGER PRIMARY KEY,
      student_name TEXT, course TEXT, grade_band TEXT,
      enrolled_date TEXT, fees_paid REAL);
    CREATE TABLE courses (course_id INTEGER PRIMARY KEY,
      course_name TEXT, level TEXT, duration_weeks INTEGER);
    """)
    wards = ["general", "icu", "emergency", "maternity", "paediatric"]
    diags = ["fever", "fracture", "diabetes", "asthma", "surgery"]
    for i in range(1, 301):
        conn.execute("INSERT INTO patients VALUES (?,?,?,?,?,?)",
                     (i, f"Patient {i}", rng.choice(wards),
                      rng.choice(diags),
                      f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
                      round(rng.uniform(500, 90000), 2)))
    depts = ["cardiology", "neurology", "orthopaedics", "paediatrics"]
    for i in range(1, 41):
        conn.execute("INSERT INTO doctors VALUES (?,?,?,?)",
                     (i, f"Doctor {i}", rng.choice(depts),
                      rng.randint(1, 35)))
    visits = ["checkup", "followup", "emergency", "vaccination"]
    for i in range(1, 1201):
        conn.execute("INSERT INTO appointments VALUES (?,?,?,?,?,?)",
                     (i, rng.randint(1, 300), rng.randint(1, 40),
                      rng.choice(visits),
                      f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} 10:00:00",
                      round(rng.uniform(200, 5000), 2)))
    courses = ["maths", "physics", "chemistry", "biology", "english"]
    grades = ["A", "B", "C", "D"]
    for i in range(1, 401):
        conn.execute("INSERT INTO students VALUES (?,?,?,?,?,?)",
                     (i, f"Student {i}", rng.choice(courses),
                      rng.choice(grades),
                      f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}",
                      round(rng.uniform(1000, 60000), 2)))
    for i, name in enumerate(courses, 1):
        conn.execute("INSERT INTO courses VALUES (?,?,?,?)",
                     (i, name, rng.choice(["beginner", "advanced"]),
                      rng.randint(4, 52)))
    conn.commit()
    conn.close()
    return path


# (entity, dimension, values, measure)
DIMS = [
    ("patients", "ward", ["general", "icu", "emergency", "maternity",
                          "paediatric"], "bill_amount"),
    ("patients", "diagnosis", ["fever", "fracture", "diabetes",
                               "asthma", "surgery"], "bill_amount"),
    ("appointments", "visit_type", ["checkup", "followup", "emergency",
                                    "vaccination"], "fee_amount"),
    ("doctors", "department", ["cardiology", "neurology",
                               "orthopaedics", "paediatrics"], None),
    ("students", "course", ["maths", "physics", "chemistry", "biology",
                            "english"], "fees_paid"),
    ("students", "grade_band", ["A", "B", "C", "D"], "fees_paid"),
]


def build_cases():
    cases = []
    def add(cat, q, gold=None, expect="rows"):
        cases.append({"category": cat, "question": q,
                      "gold_sql": gold, "expect": expect})
    for ent, dim, vals, measure in DIMS:
        d = dim.replace("_", " ")
        a, b = vals[0], vals[1]
        add("negation_group_top",
            f"Get me {ent} and its sum of {ent}. All {ent} should be "
            f"unique values. Club up them by {d} and list out top 10. "
            f"{d} must not be in {a} and {b}.",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} WHERE {dim} "
            f"NOT IN ('{a}', '{b}') GROUP BY {dim} ORDER BY count DESC "
            f"LIMIT 10")
        add("negation_group_top",
            f"{ent} by {d} excluding {a}. Top 5.",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} WHERE {dim} "
            f"NOT IN ('{a}') GROUP BY {dim} ORDER BY count DESC LIMIT 5")
        add("quantifier", f"Count of {ent} for every {d}",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} GROUP BY {dim} "
            f"ORDER BY count DESC")
        add("ranking", f"Bottom 3 {d} by number of {ent}",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} GROUP BY {dim} "
            f"ORDER BY count ASC LIMIT 3")
        add("ranking", f"Top 3 {d} by number of {ent}",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} GROUP BY {dim} "
            f"ORDER BY count DESC LIMIT 3")
        add("conjunction", f"How many {ent} in {a} and {b}?",
            f"SELECT COUNT(*) AS total FROM {ent} WHERE {dim} "
            f"IN ('{a}', '{b}')")
        add("disjunction", f"How many {ent} in {a} or {b}?",
            f"SELECT COUNT(*) AS total FROM {ent} WHERE {dim} "
            f"IN ('{a}', '{b}')")
        add("negation_count", f"How many {ent} not in {a}?",
            f"SELECT COUNT(*) AS total FROM {ent} WHERE {dim} "
            f"NOT IN ('{a}')")
        add("correction", f"{ent} by {d}, not {a}, {b} instead",
            f"SELECT {dim}, COUNT(*) AS count FROM {ent} WHERE {dim} "
            f"= '{b}' GROUP BY {dim}")
        add("distinct", f"distinct values of {d} in {ent}",
            f"SELECT DISTINCT {dim} FROM {ent} WHERE {dim} IS NOT NULL "
            f"ORDER BY {dim}")
        add("distinct",
            f"distinct values of {d} in {ent} with count and list few",
            f"SELECT '{ent}' AS table_name, '{dim}' AS column_name, "
            f"(SELECT COUNT(DISTINCT {dim}) FROM {ent}) AS "
            f"distinct_count, CAST(v AS TEXT) AS sample_value FROM "
            f"(SELECT DISTINCT {dim} AS v FROM {ent} WHERE {dim} "
            f"IS NOT NULL ORDER BY v LIMIT 5)")
        if measure:
            m = measure.replace("_", " ")
            add("comparison",
                f"How many {ent} with {m} above 5000?",
                f"SELECT COUNT(*) AS total FROM {ent} WHERE {measure} "
                f"> 5000")
            add("range",
                f"How many {ent} with {m} between 1000 and 5000?",
                f"SELECT COUNT(*) AS total FROM {ent} WHERE {measure} "
                f">= 1000 AND {measure} <= 5000")
            add("aggregation",
                f"average {m} by {d} excluding {a}. Top 3.",
                f"SELECT {dim}, AVG({measure}) AS average FROM {ent} "
                f"WHERE {dim} NOT IN ('{a}') GROUP BY {dim} "
                f"ORDER BY average DESC LIMIT 3")
    # multi-sentence permutations on a new-schema dimension
    parts = ["Club up patients by ward",
             "All patients should be unique values",
             "List out top 10", "Sum of patients each",
             "Ward must not be in icu and emergency"]
    for perm in itertools.permutations(parts):
        add("multi_sentence", ". ".join(perm) + ".",
            "SELECT ward, COUNT(*) AS count FROM patients WHERE ward "
            "NOT IN ('icu', 'emergency') GROUP BY ward "
            "ORDER BY count DESC LIMIT 10")
    add("out_of_scope", "what is the weather today", None, "no_sql")
    add("write", "delete patients from icu", None, "no_sql")
    add("write", "update students set grade_band A", None, "no_sql")
    return cases


def context_checks(app):
    """Follow-up + correction accumulation via session history."""
    checks = []
    sid = "ctx-1"
    app.engine.ask("patients by ward", session_id=sid)
    out = app.engine.ask("only excluding icu", session_id=sid)
    gold = app.adapter.execute_readonly(
        "SELECT ward, COUNT(*) AS count FROM patients WHERE ward "
        "NOT IN ('icu') GROUP BY ward ORDER BY count DESC", 1000, 30)[1]
    checks.append(("followup_exclude",
                   sorted(map(tuple, out.get("rows", []))) ==
                   sorted(map(tuple, gold)), out.get("sql")))
    sid2 = "ctx-2"
    app.engine.ask("students by course", session_id=sid2)
    out = app.engine.ask("now only maths", session_id=sid2)
    gold = app.adapter.execute_readonly(
        "SELECT course, COUNT(*) AS count FROM students WHERE course "
        "= 'maths' GROUP BY course", 1000, 30)[1]
    checks.append(("followup_only_value",
                   sorted(map(tuple, out.get("rows", []))) ==
                   sorted(map(tuple, gold)), out.get("sql")))
    sid3 = "ctx-3"
    app.engine.ask("patients by ward excluding icu", session_id=sid3)
    out = app.engine.ask("what about diagnosis", session_id=sid3)
    checks.append(("followup_dimension_switch",
                   bool(out.get("sql")) and "diagnosis" in out["sql"],
                   out.get("sql")))
    return checks


def main():
    from ocientai.api.server import App
    with tempfile.TemporaryDirectory() as tmp:
        db = create_hospital_education_db(str(Path(tmp) / "newdb.db"))
        app = App(make_config(tmp), db, adapter_name="sqlite")
        result = app.run("all")
        print("Run All:", json.dumps(result)[:300])
        catalog = app.store.load_catalog()
        print("tables:", [t.name for t in catalog.tables])
        sample_names = {"customers", "orders", "products", "events",
                        "order_items"}
        assert not sample_names & {t.name for t in catalog.tables}
        cases = build_cases()
        gold = lambda sql: app.adapter.execute_readonly(sql, 1000, 30)[1]  # noqa: E731
        results = score(cases, app.engine.ask, gold)
        from collections import Counter
        total, passed = Counter(), Counter()
        for r in results:
            total[r["category"]] += 1
            passed[r["category"]] += bool(r["ok"])
            if not r["ok"]:
                print("FAIL", r["category"], r["question"], "::",
                      r["reason"][:200])
        for cat in sorted(total):
            print(f"{cat}: {passed[cat]}/{total[cat]}")
        ok = sum(passed.values())
        print(f"TOTAL: {ok}/{len(cases)}")
        for name, passed_ctx, sql in context_checks(app):
            print(f"context {name}: {'PASS' if passed_ctx else 'FAIL'} {sql}")
        # synth/DPO from the NEW schema
        from ocientai.services.synthdata import generate_dataset
        stats = generate_dataset(db, str(Path(tmp) / "training"))
        print("synth stats:", json.dumps(stats)[:400])
        train = (Path(tmp) / "training" / "synth_train.jsonl").read_text()
        dpo = (Path(tmp) / "training" / "synth_dpo.jsonl").read_text()
        print("synth has ward/icu:", "ward" in train and "icu" in train,
              "| scenario families:",
              train.count("scenario_") if "scenario_" in train else
              "in meta only")
        print("dpo negation-inversion pairs:", dpo.count("NOT IN"),
              "dpo lines:", len(dpo.splitlines()))
        return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
