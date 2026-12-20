#!/usr/bin/env python3
"""Unseen-domain proof: hospital, sales, auctions, network, military.

Each schema is built fresh, Run All, then catalog-generated combinatorial
cases (gen_catalog_combinatorial) scored row-for-row vs gold SQL.
No domain table/column name appears in engine code; cases derive from
each catalog alone.
Usage: python3 eval/run_domains.py [domain ...]
"""
import random
import sqlite3
import zlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "eval"))
from gen_catalog_combinatorial import generate_cases  # noqa: E402
from run_catalog_combinatorial import score_app  # noqa: E402

DOMAINS = {
    "hospital": ("""
    CREATE TABLE wards (ward_id INTEGER PRIMARY KEY, ward_name TEXT,
      wing TEXT, bed_capacity INTEGER);
    CREATE TABLE clinicians (clinician_id INTEGER PRIMARY KEY,
      clinician_name TEXT, specialty TEXT, years_service INTEGER);
    CREATE TABLE admissions (admission_id INTEGER PRIMARY KEY,
      ward_id INTEGER, clinician_id INTEGER, triage_level TEXT,
      admitted_ts TEXT, treatment_cost REAL);
    CREATE TABLE lab_results (result_id INTEGER PRIMARY KEY,
      admission_id INTEGER, test_type TEXT, result_status TEXT,
      measured_value REAL);""", [
        ("wards", 12, lambda r, i: (i, f"Ward {i}",
         r.choice(["north", "south", "east", "west"]), r.randint(10, 80))),
        ("clinicians", 60, lambda r, i: (i, f"Clinician {i}",
         r.choice(["cardio", "neuro", "ortho", "paeds", "general"]),
         r.randint(1, 35))),
        ("admissions", 900, lambda r, i: (i, r.randint(1, 12),
         r.randint(1, 60), r.choice(["urgent", "routine", "critical"]),
         f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d} 09:00:00",
         round(r.uniform(500, 90000), 2))),
        ("lab_results", 1500, lambda r, i: (i, r.randint(1, 900),
         r.choice(["blood", "scan", "culture", "biopsy"]),
         r.choice(["normal", "abnormal", "pending"]),
         round(r.uniform(1, 500), 2))),
    ]),
    "sales": ("""
    CREATE TABLE territories (territory_id INTEGER PRIMARY KEY,
      territory_name TEXT, region TEXT, quota_amount REAL);
    CREATE TABLE reps (rep_id INTEGER PRIMARY KEY, rep_name TEXT,
      team TEXT, commission_rate REAL);
    CREATE TABLE deals (deal_id INTEGER PRIMARY KEY,
      territory_id INTEGER, rep_id INTEGER, stage TEXT,
      closed_ts TEXT, deal_value REAL);
    CREATE TABLE shipments (shipment_id INTEGER PRIMARY KEY,
      deal_id INTEGER, carrier TEXT, shipment_status TEXT,
      weight_kg REAL);""", [
        ("territories", 10, lambda r, i: (i, f"Territory {i}",
         r.choice(["apac", "emea", "amer", "latam"]),
         round(r.uniform(1e5, 9e5), 2))),
        ("reps", 50, lambda r, i: (i, f"Rep {i}",
         r.choice(["alpha", "beta", "gamma"]), round(r.uniform(2, 15), 2))),
        ("deals", 1000, lambda r, i: (i, r.randint(1, 10),
         r.randint(1, 50), r.choice(["won", "lost", "open", "negotiating"]),
         f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d} 12:00:00",
         round(r.uniform(1000, 200000), 2))),
        ("shipments", 800, lambda r, i: (i, r.randint(1, 1000),
         r.choice(["dhl", "fedex", "ups", "local"]),
         r.choice(["delivered", "transit", "returned"]),
         round(r.uniform(1, 500), 2))),
    ]),
    "auctions": ("""
    CREATE TABLE auction_houses (house_id INTEGER PRIMARY KEY,
      house_name TEXT, city TEXT, founded_year INTEGER);
    CREATE TABLE lots (lot_id INTEGER PRIMARY KEY, house_id INTEGER,
      category TEXT, lot_status TEXT, reserve_price REAL);
    CREATE TABLE bids (bid_id INTEGER PRIMARY KEY, lot_id INTEGER,
      bidder_ref TEXT, bid_ts TEXT, bid_amount REAL);
    CREATE TABLE settlements (settlement_id INTEGER PRIMARY KEY,
      lot_id INTEGER, payment_method TEXT, settled_amount REAL);""", [
        ("auction_houses", 8, lambda r, i: (i, f"House {i}",
         r.choice(["london", "paris", "mumbai", "tokyo"]),
         r.randint(1900, 2020))),
        ("lots", 600, lambda r, i: (i, r.randint(1, 8),
         r.choice(["art", "watch", "car", "jewellery", "wine"]),
         r.choice(["open", "sold", "unsold", "withdrawn"]),
         round(r.uniform(100, 500000), 2))),
        ("bids", 2400, lambda r, i: (i, r.randint(1, 600),
         f"bidder{r.randint(1,200)}",
         f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d} 18:00:00",
         round(r.uniform(100, 600000), 2))),
        ("settlements", 400, lambda r, i: (i, r.randint(1, 600),
         r.choice(["card", "wire", "cash"]),
         round(r.uniform(100, 600000), 2))),
    ]),
    "network": ("""
    CREATE TABLE sites (site_id INTEGER PRIMARY KEY, site_name TEXT,
      country TEXT, rack_count INTEGER);
    CREATE TABLE devices (device_id INTEGER PRIMARY KEY,
      site_id INTEGER, device_type TEXT, firmware TEXT,
      uptime_hours REAL);
    CREATE TABLE links (link_id INTEGER PRIMARY KEY,
      device_id INTEGER, protocol TEXT, link_status TEXT,
      bandwidth_mbps REAL);
    CREATE TABLE incidents (incident_id INTEGER PRIMARY KEY,
      device_id INTEGER, severity TEXT, opened_ts TEXT,
      resolution_hours REAL);""", [
        ("sites", 15, lambda r, i: (i, f"Site {i}",
         r.choice(["india", "singapore", "germany", "brazil"]),
         r.randint(5, 200))),
        ("devices", 500, lambda r, i: (i, r.randint(1, 15),
         r.choice(["router", "switch", "firewall", "server"]),
         r.choice(["v1", "v2", "v3"]), round(r.uniform(10, 9000), 2))),
        ("links", 1200, lambda r, i: (i, r.randint(1, 500),
         r.choice(["bgp", "ospf", "mpls", "ethernet"]),
         r.choice(["up", "down", "degraded"]),
         round(r.uniform(10, 100000), 2))),
        ("incidents", 700, lambda r, i: (i, r.randint(1, 500),
         r.choice(["low", "medium", "high", "critical"]),
         f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d} 03:00:00",
         round(r.uniform(1, 72), 2))),
    ]),
    "military": ("""
    CREATE TABLE bases (base_id INTEGER PRIMARY KEY, base_name TEXT,
      command TEXT, personnel_strength INTEGER);
    CREATE TABLE units (unit_id INTEGER PRIMARY KEY, base_id INTEGER,
      unit_type TEXT, readiness TEXT, vehicle_count INTEGER);
    CREATE TABLE missions (mission_id INTEGER PRIMARY KEY,
      unit_id INTEGER, mission_type TEXT, mission_status TEXT,
      started_ts TEXT, duration_days REAL);
    CREATE TABLE supplies (supply_id INTEGER PRIMARY KEY,
      unit_id INTEGER, supply_type TEXT, stock_level REAL);""", [
        ("bases", 10, lambda r, i: (i, f"Base {i}",
         r.choice(["northern", "southern", "eastern", "western"]),
         r.randint(500, 20000))),
        ("units", 120, lambda r, i: (i, r.randint(1, 10),
         r.choice(["infantry", "armour", "artillery", "signals"]),
         r.choice(["ready", "training", "maintenance"]),
         r.randint(0, 300))),
        ("missions", 800, lambda r, i: (i, r.randint(1, 120),
         r.choice(["patrol", "exercise", "relief", "escort"]),
         r.choice(["active", "complete", "planned"]),
         f"2026-{r.randint(1,12):02d}-{r.randint(1,28):02d} 06:00:00",
         round(r.uniform(1, 90), 2))),
        ("supplies", 600, lambda r, i: (i, r.randint(1, 120),
         r.choice(["fuel", "rations", "medical", "ammunition"]),
         round(r.uniform(0, 10000), 2))),
    ]),
}


def create_db(domain, path):
    schema, tables = DOMAINS[domain]
    # Stable seed: hash() is randomised per process for strings, which
    # made case counts differ between runs (8,065 vs 8,017).
    rng = random.Random(zlib.crc32(domain.encode()))
    conn = sqlite3.connect(path)
    conn.executescript(schema)
    for name, count, gen in tables:
        rows = [gen(rng, i) for i in range(1, count + 1)]
        marks = ",".join("?" * len(rows[0]))
        conn.executemany(f"INSERT INTO {name} VALUES ({marks})", rows)
    conn.commit()
    conn.close()
    return path


def main():
    from _oa_helpers import make_config
    from ocientai.api.server import App
    wanted = sys.argv[1:] or list(DOMAINS)
    grand_ok = grand_total = 0
    for domain in wanted:
        with tempfile.TemporaryDirectory() as tmp:
            db = create_db(domain, f"{tmp}/{domain}.db")
            app = App(make_config(tmp), db, adapter_name="sqlite")
            app.run("all")
            catalog = app.store.load_catalog()
            cases = generate_cases(catalog)
            results = score_app(app, cases)
            ok = sum(r["ok"] for r in results)
            print(f"== {domain}: {ok}/{len(results)}")
            for r in results:
                if not r["ok"]:
                    print(f"  FAIL [{r['category']}] {r['question']} :: "
                          f"{r['reason']}")
            grand_ok, grand_total = grand_ok + ok, grand_total + len(results)
    print(f"GRAND TOTAL: {grand_ok}/{grand_total}")
    return 0 if grand_ok == grand_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
