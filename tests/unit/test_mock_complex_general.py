"""Mock complex shapes must compose from the catalog, not sample names.

Same question shapes as eval/questions_joins_big.jsonl, asked against a
renamed schema (members/gadgets/rentals/rental_lines/activities) with
different columns and profiled values.  Generated SQL is executed and
compared row-for-row with hand-written gold SQL for that schema.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import run_tests  # noqa: E402
from ocientai.adapters.mock_llm import MockLlmProvider  # noqa: E402

SCHEMA = """SCHEMA:
TABLE members (member_id INTEGER PK; member_name TEXT; town TEXT values=Northgate|Southport; tier TEXT values=standard|premium; joined_date TEXT)
TABLE gadgets (gadget_id INTEGER PK; gadget_name TEXT; kind TEXT values=audio|kitchen|garden; list_price REAL)
TABLE rentals (rental_id INTEGER PK; member_id INTEGER; rented_ts TEXT; state TEXT values=finished|cancelled|refunded|pending; charge_amount REAL; source TEXT values=desk|online)
TABLE rental_lines (rental_id INTEGER; gadget_id INTEGER; units INTEGER; line_charge REAL)
TABLE activities (activity_id INTEGER PK; member_id INTEGER; activity_ts TEXT; activity_kind TEXT values=enter|seen|paid|leave; platform TEXT values=mobile|desktop)
JOIN rental_lines.gadget_id = gadgets.gadget_id
JOIN rental_lines.rental_id = rentals.rental_id
JOIN rentals.member_id = members.member_id
JOIN activities.member_id = members.member_id
"""

DDL = """
CREATE TABLE members (member_id INTEGER PRIMARY KEY, member_name TEXT,
    town TEXT, tier TEXT, joined_date TEXT);
CREATE TABLE gadgets (gadget_id INTEGER PRIMARY KEY, gadget_name TEXT,
    kind TEXT, list_price REAL);
CREATE TABLE rentals (rental_id INTEGER PRIMARY KEY, member_id INTEGER,
    rented_ts TEXT, state TEXT, charge_amount REAL, source TEXT);
CREATE TABLE rental_lines (rental_id INTEGER, gadget_id INTEGER,
    units INTEGER, line_charge REAL);
CREATE TABLE activities (activity_id INTEGER PRIMARY KEY, member_id INTEGER,
    activity_ts TEXT, activity_kind TEXT, platform TEXT);
INSERT INTO members VALUES
 (1,'Asha','Northgate','premium','2025-01-05'),
 (2,'Bala','Northgate','standard','2025-01-20'),
 (3,'Cira','Southport','premium','2025-02-11'),
 (4,'Dev','Southport','standard','2025-03-02');
INSERT INTO gadgets VALUES
 (1,'Speaker','audio',100),(2,'Mixer','kitchen',200),
 (3,'Hose','garden',50),(4,'Headphones','audio',300);
INSERT INTO rentals VALUES
 (1,1,'2026-01-03','finished',1000,'desk'),
 (2,1,'2026-02-03','finished',2000,'online'),
 (3,1,'2026-02-10','cancelled',500,'desk'),
 (4,2,'2026-01-15','finished',700,'online'),
 (5,3,'2026-03-01','refunded',900,'desk'),
 (6,3,'2026-03-05','finished',300,'desk');
INSERT INTO rental_lines VALUES
 (1,1,2,400),(1,2,1,600),(2,1,3,1500),(2,4,1,500),
 (4,3,4,700),(5,2,2,900),(6,1,1,300);
INSERT INTO activities VALUES
 (1,1,'2026-01-01','enter','mobile'),(2,1,'2026-01-02','seen','mobile'),
 (3,1,'2026-01-03','paid','mobile'),(4,2,'2026-01-04','seen','desktop'),
 (5,3,'2026-01-05','enter','desktop'),(6,3,'2026-01-06','paid','desktop');
"""

CASES = [
    ("How many members have never placed a finished rental?",
     "SELECT COUNT(*) AS total FROM members m WHERE NOT EXISTS "
     "(SELECT 1 FROM rentals r WHERE r.member_id=m.member_id "
     "AND r.state='finished')"),
    ("Which gadgets have never appeared in a finished rental?",
     "SELECT g.gadget_name FROM gadgets g WHERE NOT EXISTS "
     "(SELECT 1 FROM rental_lines l JOIN rentals r "
     "ON r.rental_id=l.rental_id WHERE l.gadget_id=g.gadget_id "
     "AND r.state='finished')"),
    ("How many members have seen but never paid?",
     "SELECT COUNT(*) AS total FROM members m WHERE EXISTS "
     "(SELECT 1 FROM activities a WHERE a.member_id=m.member_id "
     "AND a.activity_kind='seen') AND NOT EXISTS "
     "(SELECT 1 FROM activities a WHERE a.member_id=m.member_id "
     "AND a.activity_kind='paid')"),
    ("Show every member including those with no finished rentals, "
     "with their finished rental count",
     "SELECT m.member_name, COUNT(r.rental_id) AS finished_rentals "
     "FROM members m LEFT JOIN rentals r ON r.member_id=m.member_id "
     "AND r.state='finished' GROUP BY m.member_id, m.member_name"),
    ("Show every gadget including those never rented in finished "
     "rentals, with units rented in finished rentals",
     "SELECT g.gadget_name, COALESCE(SUM(l.units),0) AS total_units "
     "FROM gadgets g LEFT JOIN rental_lines l "
     "ON l.gadget_id=g.gadget_id LEFT JOIN rentals r "
     "ON r.rental_id=l.rental_id AND r.state='finished' "
     "GROUP BY g.gadget_id, g.gadget_name"),
    ("How many members have both enter and paid activities?",
     "SELECT COUNT(DISTINCT a.member_id) AS total FROM activities a "
     "JOIN activities b ON b.member_id=a.member_id "
     "WHERE a.activity_kind='enter' AND b.activity_kind='paid'"),
    ("How many member pairs share the same town?",
     "SELECT COUNT(*) AS total FROM members a JOIN members b "
     "ON b.town=a.town AND b.member_id>a.member_id"),
    ("How many distinct premium members bought kitchen gadgets?",
     "SELECT COUNT(DISTINCT m.member_id) AS total FROM members m "
     "JOIN rentals r ON r.member_id=m.member_id "
     "JOIN rental_lines l ON l.rental_id=r.rental_id "
     "JOIN gadgets g ON g.gadget_id=l.gadget_id "
     "WHERE m.tier='premium' AND g.kind='kitchen'"),
    ("distinct buyers who bought audio",
     "SELECT COUNT(DISTINCT r.member_id) AS total FROM rentals r "
     "JOIN rental_lines l ON l.rental_id=r.rental_id "
     "JOIN gadgets g ON g.gadget_id=l.gadget_id WHERE g.kind='audio'"),
    ("Most rentals by member",
     "SELECT m.member_name, COUNT(*) AS count FROM members m "
     "JOIN rentals r ON r.member_id=m.member_id "
     "GROUP BY m.member_name ORDER BY count DESC LIMIT 5"),
    ("Revenue from finished rentals that contain audio, "
     "without double counting rentals",
     "SELECT SUM(charge_amount) AS total FROM rentals "
     "WHERE state='finished' AND rental_id IN "
     "(SELECT l.rental_id FROM rental_lines l JOIN gadgets g "
     "ON g.gadget_id=l.gadget_id WHERE g.kind='audio')"),
    ("Average units per rental by source",
     "SELECT r.source, AVG(x.v) AS average FROM rentals r JOIN "
     "(SELECT rental_id, SUM(units) AS v FROM rental_lines "
     "GROUP BY rental_id) x ON x.rental_id=r.rental_id "
     "GROUP BY r.source"),
    ("Revenue by gadget kind from rental lines",
     "SELECT g.kind, SUM(l.line_charge) AS total FROM rental_lines l "
     "JOIN gadgets g ON g.gadget_id=l.gadget_id GROUP BY g.kind"),
    ("Revenue by gadget kind for members in Northgate",
     "SELECT g.kind, SUM(l.line_charge) AS total FROM rental_lines l "
     "JOIN rentals r ON r.rental_id=l.rental_id "
     "JOIN members m ON m.member_id=r.member_id "
     "JOIN gadgets g ON g.gadget_id=l.gadget_id "
     "WHERE m.town='Northgate' GROUP BY g.kind"),
    ("Rental count by member tier and source",
     "SELECT m.tier, r.source, COUNT(*) AS count FROM rentals r "
     "JOIN members m ON m.member_id=r.member_id "
     "GROUP BY m.tier, r.source"),
    ("Revenue by town and source",
     "SELECT m.town, r.source, SUM(r.charge_amount) AS total "
     "FROM rentals r JOIN members m ON m.member_id=r.member_id "
     "GROUP BY m.town, r.source"),
    ("Top 2 members by finished rental revenue",
     "SELECT m.member_name, SUM(r.charge_amount) AS total "
     "FROM members m JOIN rentals r ON r.member_id=m.member_id "
     "WHERE r.state='finished' GROUP BY m.member_id, m.member_name "
     "ORDER BY total DESC LIMIT 2"),
    ("Top 2 gadgets by units rented",
     "SELECT g.gadget_name, SUM(l.units) AS total FROM gadgets g "
     "JOIN rental_lines l ON l.gadget_id=g.gadget_id "
     "GROUP BY g.gadget_id, g.gadget_name ORDER BY total DESC LIMIT 2"),
    ("Top 2 gadgets by revenue from premium members",
     "SELECT g.gadget_name, SUM(l.line_charge) AS total FROM gadgets g "
     "JOIN rental_lines l ON l.gadget_id=g.gadget_id "
     "JOIN rentals r ON r.rental_id=l.rental_id "
     "JOIN members m ON m.member_id=r.member_id "
     "WHERE m.tier='premium' GROUP BY g.gadget_id, g.gadget_name "
     "ORDER BY total DESC LIMIT 2"),
    ("Members who spent more than 1500 in total",
     "SELECT m.member_name, SUM(r.charge_amount) AS total "
     "FROM members m JOIN rentals r ON r.member_id=m.member_id "
     "GROUP BY m.member_id, m.member_name "
     "HAVING SUM(r.charge_amount) > 1500"),
    ("Towns with revenue above 1000",
     "SELECT m.town, SUM(r.charge_amount) AS total FROM rentals r "
     "JOIN members m ON m.member_id=r.member_id GROUP BY m.town "
     "HAVING SUM(r.charge_amount) > 1000"),
    ("Gadget kinds with units rented above 5",
     "SELECT g.kind, SUM(l.units) AS total FROM rental_lines l "
     "JOIN gadgets g ON g.gadget_id=l.gadget_id GROUP BY g.kind "
     "HAVING SUM(l.units) > 5"),
    ("List repeat members",
     "SELECT m.member_name, COUNT(*) AS count FROM members m "
     "JOIN rentals r ON r.member_id=m.member_id "
     "GROUP BY m.member_id, m.member_name HAVING COUNT(*) > 1"),
    ("How many repeat members placed more than 2 rentals?",
     "SELECT COUNT(*) AS total FROM (SELECT member_id FROM rentals "
     "GROUP BY member_id HAVING COUNT(*) > 2)"),
    ("Monthly revenue with month-over-month growth percentage",
     "WITH m AS (SELECT substr(rented_ts,1,7) AS period, "
     "SUM(charge_amount) AS total FROM rentals GROUP BY period) "
     "SELECT period, total, ROUND(100.0*(total-LAG(total) OVER "
     "(ORDER BY period))/LAG(total) OVER (ORDER BY period),2) "
     "AS growth_pct FROM m"),
    ("Revenue share percentage by source",
     "SELECT source, SUM(charge_amount) AS total, "
     "ROUND(100.0*SUM(charge_amount)/SUM(SUM(charge_amount)) OVER (),2) "
     "AS share_pct FROM rentals GROUP BY source"),
    ("Top gadget in each kind by units rented",
     "WITH x AS (SELECT g.kind, g.gadget_name, SUM(l.units) AS total, "
     "ROW_NUMBER() OVER (PARTITION BY g.kind ORDER BY SUM(l.units) DESC) "
     "AS rn FROM gadgets g JOIN rental_lines l "
     "ON l.gadget_id=g.gadget_id "
     "GROUP BY g.kind, g.gadget_id, g.gadget_name) "
     "SELECT kind, gadget_name, total FROM x WHERE rn=1"),
    ("Top member in each town by spending",
     "WITH x AS (SELECT m.town, m.member_name, "
     "SUM(r.charge_amount) AS total, ROW_NUMBER() OVER "
     "(PARTITION BY m.town ORDER BY SUM(r.charge_amount) DESC) AS rn "
     "FROM members m JOIN rentals r ON r.member_id=m.member_id "
     "GROUP BY m.town, m.member_id, m.member_name) "
     "SELECT town, member_name, total FROM x WHERE rn=1"),
    ("Top 2 members by spending with their rank",
     "WITH x AS (SELECT m.member_name, SUM(r.charge_amount) AS total "
     "FROM members m JOIN rentals r ON r.member_id=m.member_id "
     "GROUP BY m.member_id, m.member_name) "
     "SELECT member_name, total, RANK() OVER (ORDER BY total DESC) "
     "AS rank FROM x ORDER BY total DESC LIMIT 2"),
    ("Members by joined month with their total revenue",
     "SELECT substr(m.joined_date,1,7) AS period, "
     "COUNT(DISTINCT m.member_id) AS members, "
     "SUM(r.charge_amount) AS total FROM members m "
     "LEFT JOIN rentals r ON r.member_id=m.member_id GROUP BY period"),
    ("How many members spent above the average member spending?",
     "WITH x AS (SELECT member_id, SUM(charge_amount) AS total "
     "FROM rentals GROUP BY member_id) SELECT COUNT(*) AS total "
     "FROM x WHERE total > (SELECT AVG(total) FROM x)"),
    ("How many gadgets are priced above the average price in their kind?",
     "SELECT COUNT(*) AS total FROM gadgets g WHERE g.list_price > "
     "(SELECT AVG(list_price) FROM gadgets x WHERE x.kind=g.kind)"),
    ("Finished revenue as a percentage of total revenue",
     "SELECT ROUND(100.0*SUM(CASE WHEN state='finished' "
     "THEN charge_amount ELSE 0 END)/SUM(charge_amount),2) "
     "AS finished_pct FROM rentals"),
    ("Cancellation rate percentage by source",
     "SELECT source, ROUND(100.0*SUM(CASE WHEN state='cancelled' "
     "THEN 1 ELSE 0 END)/COUNT(*),2) AS cancellation_pct "
     "FROM rentals GROUP BY source"),
    ("Refund rate percentage by town",
     "SELECT m.town, ROUND(100.0*SUM(CASE WHEN r.state='refunded' "
     "THEN 1 ELSE 0 END)/COUNT(*),2) AS refund_pct FROM rentals r "
     "JOIN members m ON m.member_id=r.member_id GROUP BY m.town"),
    ("Distinct active members by month",
     "SELECT substr(rented_ts,1,7) AS period, "
     "COUNT(DISTINCT member_id) AS members FROM rentals "
     "GROUP BY period"),
    ("Revenue by tier for members who joined in 2025 and rented "
     "through the desk",
     "SELECT m.tier, SUM(r.charge_amount) AS total FROM members m "
     "JOIN rentals r ON r.member_id=m.member_id "
     "WHERE substr(m.joined_date,1,4)='2025' AND r.source='desk' "
     "GROUP BY m.tier"),
]

SAMPLE_NAMES = ("customers", "orders", "products", "order_items",
                "events", "completed", "electronics", "chennai",
                "customer_id", "total_amount", "unit_price")


def _rows(conn, sql):
    return sorted(str(row) for row in conn.execute(sql).fetchall())


def test_complex_shapes_compose_on_renamed_schema():
    conn = sqlite3.connect(":memory:")
    conn.executescript(DDL)
    mock = MockLlmProvider()
    failures = []
    for question, gold in CASES:
        result = mock.generate_sql("sys", SCHEMA + "\nQUESTION: " + question)
        if not result.sql:
            failures.append((question, "clarify/no SQL", result.explanation))
            continue
        leaked = [name for name in SAMPLE_NAMES
                  if name in result.sql.lower()]
        if leaked:
            failures.append((question, f"sample names {leaked}", result.sql))
        elif _rows(conn, result.sql) != _rows(conn, gold):
            failures.append((question, result.sql, gold))
    assert not failures, failures


if __name__ == "__main__":
    run_tests(globals())
