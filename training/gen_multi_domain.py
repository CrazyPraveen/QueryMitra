#!/usr/bin/env python3
"""Regenerate training data across unseen-domain schemas + sample + housing."""
import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "eval"))
from run_domains import DOMAINS, create_db  # noqa: E402
from ocientai.services.sample import create_sample_db  # noqa: E402
from ocientai.services.synthdata import generate_multi_domain_dataset  # noqa: E402
import sqlite3, random
def housing(path):
    conn = sqlite3.connect(path); rng = random.Random(7)
    conn.executescript("""
    CREATE TABLE dwellings (dwelling_id INTEGER PRIMARY KEY, district TEXT, dwelling_type TEXT, bedrooms INTEGER, rent_amount REAL, listed_ts TEXT);
    CREATE TABLE leases (lease_id INTEGER PRIMARY KEY, dwelling_id INTEGER, tenant_segment TEXT, monthly_fee REAL, started_ts TEXT);
    CREATE TABLE inspections (inspection_id INTEGER PRIMARY KEY, dwelling_id INTEGER, inspector_team TEXT, outcome TEXT, score_value REAL);""")
    for i in range(1, 201):
        conn.execute("INSERT INTO dwellings VALUES (?,?,?,?,?,?)", (i, rng.choice(["north","south","east","west"]), rng.choice(["flat","house","studio"]), rng.randint(1,5), round(rng.uniform(600,3000),2), f"2026-{rng.randint(1,12):02d}-15 09:00:00"))
    for i in range(1, 161):
        conn.execute("INSERT INTO leases VALUES (?,?,?,?,?)", (i, rng.randint(1,200), rng.choice(["family","student","professional"]), round(rng.uniform(30,200),2), f"2026-{rng.randint(1,12):02d}-01 09:00:00"))
    for i in range(1, 241):
        conn.execute("INSERT INTO inspections VALUES (?,?,?,?,?)", (i, rng.randint(1,200), rng.choice(["alpha","beta","gamma"]), rng.choice(["pass","fail","followup"]), round(rng.uniform(1,100),2)))
    conn.commit(); conn.close(); return path
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        paths = {}
        for domain in DOMAINS:
            paths[domain] = create_db(domain, str(Path(td) / f"{domain}.db")) or str(Path(td) / f"{domain}.db")
        paths["housing"] = housing(str(Path(td) / "housing.db"))
        sample = str(Path(td) / "sample.db"); create_sample_db(sample); paths["sample"] = sample
        print(generate_multi_domain_dataset(paths, str(ROOT / "training/data"), per_domain_cap=150))
