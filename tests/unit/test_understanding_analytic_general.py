"""General-class regression tests for catalog-derived slot parsing.

Shapes (not memorised questions): row/dimension nouns derive from
table/column token morphology, measures are never id/type columns,
group/filter/join slots compose, big shapes (multi-measure, ratio,
having, window, moving average, growth, weekday/weekend, buckets,
median, above/below-average, duplicate, data-quality OR, peak hour
by day-of-week) compose from slots, and ungrounded shapes clarify.
A renamed schema proves nothing is domain-hardcoded.
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from _oa_helpers import run_tests  # noqa: E402
from ocientai.adapters.mock_llm import MockLlmProvider  # noqa: E402
from ocientai.domain.catalog import Catalog, Column, Join, Table  # noqa: E402
from ocientai.services import understanding as U  # noqa: E402


def _catalog(spec, joins=()):
    return Catalog(tables=[
        Table(name=name, columns=[
            Column(name=col, data_type=typ, is_primary_key=bool(pk))
            for col, typ, pk in cols])
        for name, cols in spec.items()],
        joins=[Join(*j) for j in joins])


TAXI_SPEC = {
    "customers": [("customer_id", "INTEGER", 1),
                  ("customer_name", "TEXT", 0), ("email", "TEXT", 0),
                  ("city", "TEXT", 0), ("segment", "TEXT", 0),
                  ("signup_date", "TEXT", 0)],
    "orders": [("order_id", "INTEGER", 1),
               ("customer_id", "INTEGER", 0), ("order_ts", "TEXT", 0),
               ("status", "TEXT", 0), ("total_amount", "REAL", 0),
               ("channel", "TEXT", 0)],
    "rides": [("vendor_id", "INTEGER", 0),
              ("pickup_datetime", "TEXT", 0),
              ("dropoff_datetime", "TEXT", 0),
              ("passenger_count", "INTEGER", 0),
              ("trip_distance", "REAL", 0),
              ("pu_location_id", "INTEGER", 0),
              ("do_location_id", "INTEGER", 0),
              ("payment_type", "INTEGER", 0),
              ("fare_amount", "REAL", 0), ("tip_amount", "REAL", 0),
              ("total_amount", "REAL", 0),
              ("airport_fee", "REAL", 0)],
}
TAXI_JOINS = [("orders", "customer_id", "customers", "customer_id")]


def _db():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
    CREATE TABLE customers(customer_id INTEGER PRIMARY KEY,
      customer_name TEXT, email TEXT, city TEXT, segment TEXT,
      signup_date TEXT);
    CREATE TABLE orders(order_id INTEGER PRIMARY KEY,
      customer_id INTEGER, order_ts TEXT, status TEXT,
      total_amount REAL, channel TEXT);
    CREATE TABLE rides(vendor_id INTEGER, pickup_datetime TEXT,
      dropoff_datetime TEXT, passenger_count INTEGER,
      trip_distance REAL, pu_location_id INTEGER,
      do_location_id INTEGER, payment_type INTEGER,
      fare_amount REAL, tip_amount REAL, total_amount REAL,
      airport_fee REAL);
    """)
    cities = ["Chennai", "Bengaluru", "Mumbai"]
    segs = ["retail", "wholesale", "online"]
    for i in range(1, 121):
        email = None if i % 40 == 0 else (
            "dup@x.com" if i <= 3 else f"u{i}@x.com")
        conn.execute("INSERT INTO customers VALUES (?,?,?,?,?,?)",
                     (i, f"C{i}", email, cities[i % 3], segs[i % 3],
                      f"{2022 + i % 3}-{1 + i % 12:02d}-05"))
    for i in range(300):
        fare = 5.0 + (i % 20)
        tip = 0.0 if i % 3 == 0 else 2.0
        conn.execute(
            "INSERT INTO rides VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (1 + i % 2, f"2024-01-{1 + i % 28:02d} {i % 24:02d}:00:00",
             f"2024-01-{1 + i % 28:02d} {min(i % 24 + 1, 23):02d}:00:00",
             1 + i % 4, 1.0 + i % 10, 100 + i % 5, 200 + i % 4,
             1 + i % 2, fare, tip, fare + tip + 1,
             1.0 if i % 4 == 0 else 0.0))
    conn.commit()
    return conn


def _ask(question, catalog=None, conn=None):
    catalog = catalog or _catalog(TAXI_SPEC, TAXI_JOINS)
    parsed = U.understand(question, catalog, [], [])
    if parsed.operation == "clarify_ambiguous":
        return None, parsed
    composed = U.compose_sql(parsed, catalog, "sqlite")
    if composed is None:
        return None, parsed
    sql = composed[0]
    rows = conn.execute(sql).fetchall() if conn else None
    return (sql, rows), parsed


def _gold(conn, sql):
    return sorted(map(str, conn.execute(sql).fetchall()))


def _check(question, gold_sql, conn=None, catalog=None):
    conn = conn or _db()
    result, parsed = _ask(question, catalog, conn)
    assert result is not None, (question, parsed.operation,
                                parsed.ambiguities)
    sql, rows = result
    assert sorted(map(str, rows)) == _gold(conn, gold_sql), \
        (question, sql, rows[:3])
    return sql


def test_entity_and_dimension_morphology():
    conn = _db()
    # row noun from table token / column base; dimension noun from
    # column base with _id/_type suffix stripped
    _check("count rides", "SELECT COUNT(*) FROM rides", conn)
    _check("how many trips", "SELECT COUNT(*) FROM rides", conn)
    _check("how many vendors",
           "SELECT COUNT(DISTINCT vendor_id) FROM rides", conn)
    _check("payment types list",
           "SELECT DISTINCT payment_type FROM rides", conn)
    _check("list cities", "SELECT DISTINCT city FROM customers", conn)
    _check("how many customers total",
           "SELECT COUNT(*) FROM customers", conn)
    _check("top 3 pickup locations by trips",
           "SELECT pu_location_id, COUNT(*) c FROM rides "
           "GROUP BY 1 ORDER BY c DESC LIMIT 3", conn)


def test_measure_eligibility_and_exact_token():
    conn = _db()
    # fare is fare_amount, never total_amount
    sql = _check("average fare", "SELECT AVG(fare_amount) FROM rides",
                 conn)
    assert "total_amount" not in sql
    # tip by payment type sums tip, never SUM(payment_type)
    sql = _check("tip total payment type separate",
                 "SELECT payment_type, SUM(tip_amount) FROM rides "
                 "GROUP BY 1", conn)
    assert "SUM(payment_type" not in sql.replace(" ", "")
    _check("average passenger per vendor",
           "SELECT vendor_id, AVG(passenger_count) FROM rides "
           "GROUP BY 1", conn)
    # average of a dimension clarifies, never a confident aggregate
    result, parsed = _ask("average payment type", conn=conn)
    assert result is None and parsed.operation == "clarify_ambiguous"


def test_grammar_short_word_order():
    conn = _db()
    _check("city wise customer count",
           "SELECT city, COUNT(*) FROM customers GROUP BY 1", conn)
    _check("segmentwise customers",
           "SELECT segment, COUNT(*) FROM customers GROUP BY 1", conn)
    _check("customers only retail segment",
           "SELECT COUNT(*) FROM customers "
           "WHERE LOWER(segment) = 'retail'", conn)
    _check("top five cities by customers",
           "SELECT city, COUNT(*) c FROM customers GROUP BY 1 "
           "ORDER BY c DESC LIMIT 5", conn)
    _check("vendor 2 trips",
           "SELECT COUNT(*) FROM rides WHERE vendor_id = 2", conn)
    _check("customers from Chennai by segment",
           "SELECT segment, COUNT(*) FROM customers "
           "WHERE LOWER(city) = 'chennai' GROUP BY 1", conn)


def test_join_and_empty_semantics():
    conn = _db()  # orders empty
    _check("customers who placed orders",
           "SELECT COUNT(*) FROM customers c WHERE EXISTS "
           "(SELECT 1 FROM orders o "
           "WHERE o.customer_id = c.customer_id)", conn)
    _check("customers with no orders",
           "SELECT COUNT(*) FROM customers c WHERE NOT EXISTS "
           "(SELECT 1 FROM orders o "
           "WHERE o.customer_id = c.customer_id)", conn)
    _check("total order amount",
           "SELECT COALESCE(SUM(total_amount), 0) FROM orders", conn)


def test_big_composer_shapes():
    conn = _db()
    _check("sum fare and tip by vendor",
           "SELECT vendor_id, SUM(fare_amount), SUM(tip_amount) "
           "FROM rides GROUP BY 1", conn)
    _check("tip as percentage of fare",
           "SELECT 100.0 * SUM(tip_amount) / SUM(fare_amount) "
           "FROM rides", conn)
    _check("percentage of trips where tip amount is zero",
           "SELECT 100.0 * SUM(CASE WHEN tip_amount = 0 THEN 1 "
           "ELSE 0 END) / COUNT(*) FROM rides", conn)
    _check("customers per city and segment where count at least 10",
           "SELECT city, segment, COUNT(*) FROM customers "
           "GROUP BY 1, 2 HAVING COUNT(*) >= 10", conn)
    _check("median fare amount",
           "SELECT fare_amount FROM rides ORDER BY fare_amount "
           "LIMIT 1 OFFSET 150", conn)
    _check("fare buckets of 10",
           "SELECT FLOOR(fare_amount / 10) * 10, COUNT(*) "
           "FROM rides GROUP BY 1", conn)
    _check("weekday vs weekend trips",
           "SELECT CASE WHEN CAST(strftime('%w', pickup_datetime) "
           "AS INTEGER) IN (0, 6) THEN 'weekend' ELSE 'weekday' END, "
           "COUNT(*) FROM rides GROUP BY 1", conn)
    _check("duplicate customer emails",
           "SELECT email, COUNT(*) FROM customers GROUP BY 1 "
           "HAVING COUNT(*) > 1", conn)
    _check("trips where dropoff before pickup or distance zero "
           "but fare positive",
           "SELECT COUNT(*) FROM rides WHERE "
           "dropoff_datetime < pickup_datetime OR "
           "(trip_distance = 0 AND fare_amount > 0)", conn)
    # window / moving / growth / peak shapes execute and are shaped
    for question, fragment in (
            ("top 2 dropoff locations for each pickup location",
             "ROW_NUMBER()"),
            ("7 day moving average of daily trips", "OVER"),
            ("segment growth from 2022 to 2024", "2022"),
            ("peak hour by day of week for rides", "ROW_NUMBER()"),
            ("pickup locations with average fare above overall "
             "average fare", "HAVING")):
        result, parsed = _ask(question, conn=conn)
        assert result is not None, (question, parsed.ambiguities)
        assert fragment in result[0], (question, result[0])


def test_ungrounded_shapes_clarify():
    conn = _db()
    for question in ("revenue by colour", "percentage of fare",
                     "growth by segment", "buckets",
                     "median by vendor", "top locations"):
        result, parsed = _ask(question, conn=conn)
        assert result is None, (question, result)
        assert parsed.operation in ("clarify_ambiguous", "complex") \
            or parsed.scope != "in_scope", \
            (question, parsed.operation, parsed.scope)


def test_renamed_schema_generalises():
    spec = {
        "clients": [("client_id", "INTEGER", 1),
                    ("client_name", "TEXT", 0),
                    ("contact_email", "TEXT", 0),
                    ("home_town", "TEXT", 0), ("plan", "TEXT", 0),
                    ("joined_on", "TEXT", 0)],
        "bookings": [("booking_id", "INTEGER", 1),
                     ("client_id", "INTEGER", 0),
                     ("booked_ts", "TEXT", 0),
                     ("charge_amount", "REAL", 0)],
        "cab_journeys": [("driver_code", "INTEGER", 0),
                         ("start_ts", "TEXT", 0),
                         ("rider_count", "INTEGER", 0),
                         ("journey_km", "REAL", 0),
                         ("pickup_zone_id", "INTEGER", 0),
                         ("pay_method", "TEXT", 0),
                         ("base_fare", "REAL", 0),
                         ("gratuity", "REAL", 0),
                         ("grand_total", "REAL", 0)],
    }
    catalog = _catalog(spec, [("bookings", "client_id", "clients",
                               "client_id")])
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
    CREATE TABLE clients(client_id INTEGER PRIMARY KEY,
      client_name TEXT, contact_email TEXT, home_town TEXT,
      plan TEXT, joined_on TEXT);
    CREATE TABLE bookings(booking_id INTEGER PRIMARY KEY,
      client_id INTEGER, booked_ts TEXT, charge_amount REAL);
    CREATE TABLE cab_journeys(driver_code INTEGER, start_ts TEXT,
      rider_count INTEGER, journey_km REAL, pickup_zone_id INTEGER,
      pay_method TEXT, base_fare REAL, gratuity REAL,
      grand_total REAL);
    """)
    for i in range(1, 61):
        conn.execute("INSERT INTO clients VALUES (?,?,?,?,?,?)",
                     (i, f"K{i}", f"k{i}@x.com",
                      ["Salem", "Erode"][i % 2],
                      ["basic", "pro"][i % 2],
                      f"{2022 + i % 3}-03-01"))
    for i in range(120):
        conn.execute("INSERT INTO cab_journeys VALUES "
                     "(?,?,?,?,?,?,?,?,?)",
                     (1 + i % 3, f"2024-02-{1 + i % 28:02d} 08:00:00",
                      1 + i % 3, 2.0 + i % 9, 10 + i % 4,
                      ["cash", "card"][i % 2], 10.0 + i % 15,
                      0.0 if i % 3 == 0 else 1.5, 30.0 + i % 15))
    conn.commit()
    _check("count cab journeys", "SELECT COUNT(*) FROM cab_journeys",
           conn, catalog)
    _check("how many drivers",
           "SELECT COUNT(DISTINCT driver_code) FROM cab_journeys",
           conn, catalog)
    _check("list towns",
           "SELECT DISTINCT home_town FROM clients", conn, catalog)
    _check("average base fare",
           "SELECT AVG(base_fare) FROM cab_journeys", conn, catalog)
    _check("gratuity total pay method separate",
           "SELECT pay_method, SUM(gratuity) FROM cab_journeys "
           "GROUP BY 1", conn, catalog)
    _check("clients who placed bookings",
           "SELECT COUNT(*) FROM clients c WHERE EXISTS "
           "(SELECT 1 FROM bookings b "
           "WHERE b.client_id = c.client_id)", conn, catalog)
    _check("median base fare",
           "SELECT base_fare FROM cab_journeys ORDER BY base_fare "
           "LIMIT 1 OFFSET 60", conn, catalog)


def test_entity_id_cross_count_and_explicit_measure_pin():
    # "<entity> id N <other entity> count": the id filter belongs to
    # the entity table where it is the PK (exhibits.exhibit_id, not
    # an FK copy on tenders/invoices), so the join path stays
    # shortest and the count does not fan out per referencing row.
    # "total <measure> of <entity> by <dimension>" pins the
    # named measure column; an intermediate table's measure
    # (exhibits.guide_price) is never substituted for it.
    spec = {
        "art_halls": [("hall_id", "INTEGER", 1),
                      ("hall_name", "TEXT", 0), ("city", "TEXT", 0)],
        "exhibits": [("exhibit_id", "INTEGER", 1),
                     ("hall_id", "INTEGER", 0), ("kind", "TEXT", 0),
                     ("guide_price", "REAL", 0)],
        "tenders": [("tender_id", "INTEGER", 1),
                    ("exhibit_id", "INTEGER", 0),
                    ("tender_amount", "REAL", 0)],
        "invoices": [("invoice_id", "INTEGER", 1),
                     ("exhibit_id", "INTEGER", 0),
                     ("paid_amount", "REAL", 0)],
    }
    joins = [("tenders", "exhibit_id", "exhibits", "exhibit_id"),
             ("exhibits", "hall_id", "art_halls", "hall_id"),
             ("invoices", "exhibit_id", "exhibits", "exhibit_id")]
    catalog = _catalog(spec, joins)
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
    CREATE TABLE art_halls(hall_id INTEGER PRIMARY KEY,
      hall_name TEXT, city TEXT);
    CREATE TABLE exhibits(exhibit_id INTEGER PRIMARY KEY,
      hall_id INTEGER, kind TEXT, guide_price REAL);
    CREATE TABLE tenders(tender_id INTEGER PRIMARY KEY,
      exhibit_id INTEGER, tender_amount REAL);
    CREATE TABLE invoices(invoice_id INTEGER PRIMARY KEY,
      exhibit_id INTEGER, paid_amount REAL);
    INSERT INTO art_halls VALUES (1,'H1','x'),(2,'H2','y');
    INSERT INTO exhibits VALUES (1,1,'art',100),(2,1,'art',200),
      (3,2,'wine',300);
    INSERT INTO tenders VALUES (1,1,10),(2,1,20),(3,1,30),
      (4,2,40),(5,3,50);
    INSERT INTO invoices VALUES (1,1,1000),(2,1,2000),(3,3,3000);
    """)
    _check("exhibit id 1 art halls count",
           "SELECT COUNT(*) FROM art_halls m JOIN exhibits e "
           "ON m.hall_id = e.hall_id WHERE e.exhibit_id = 1",
           conn, catalog)
    _check("please exhibit id 1 art halls count",
           "SELECT COUNT(*) FROM art_halls m JOIN exhibits e "
           "ON m.hall_id = e.hall_id WHERE e.exhibit_id = 1",
           conn, catalog)
    _check("total tender amount of tenders by invoices",
           "SELECT i.invoice_id, SUM(t.tender_amount) FROM tenders t "
           "JOIN exhibits e ON t.exhibit_id = e.exhibit_id "
           "JOIN invoices i ON i.exhibit_id = e.exhibit_id "
           "GROUP BY i.invoice_id", conn, catalog)
    _check("total tender amount by invoices",
           "SELECT i.invoice_id, SUM(t.tender_amount) FROM tenders t "
           "JOIN exhibits e ON t.exhibit_id = e.exhibit_id "
           "JOIN invoices i ON i.exhibit_id = e.exhibit_id "
           "GROUP BY i.invoice_id", conn, catalog)
    # grouped counts keep COUNT(*) rows-per-group semantics
    _check("tenders by invoices count",
           "SELECT i.invoice_id, COUNT(*) FROM tenders t "
           "JOIN exhibits e ON t.exhibit_id = e.exhibit_id "
           "JOIN invoices i ON i.exhibit_id = e.exhibit_id "
           "GROUP BY i.invoice_id", conn, catalog)


def test_topn_identity_having_window_chart_classes():
    # Taxi-like catalog WITH a row-identity PK (trip_id): the live
    # v1.12 classes.  "by trips" is the counted metric, never a
    # second GROUP BY trip_id; a *_count row-filter threshold is
    # not also HAVING; peak-hour windows rank over grouped aliases
    # (MySQL/TiDB ONLY_FULL_GROUP_BY-safe); a single-row percentage
    # gets no pie chart.
    spec = {
        "customers": TAXI_SPEC["customers"],
        "orders": TAXI_SPEC["orders"],
        "nyc_yellow_taxi": [
            ("trip_id", "INTEGER", 1), ("vendor_id", "INTEGER", 0),
            ("tpep_pickup_datetime", "TEXT", 0),
            ("tpep_dropoff_datetime", "TEXT", 0),
            ("passenger_count", "INTEGER", 0),
            ("trip_distance", "REAL", 0),
            ("pu_location_id", "INTEGER", 0),
            ("do_location_id", "INTEGER", 0),
            ("payment_type", "INTEGER", 0),
            ("fare_amount", "REAL", 0), ("tip_amount", "REAL", 0),
            ("total_amount", "REAL", 0), ("airport_fee", "REAL", 0)],
    }
    catalog = _catalog(spec, TAXI_JOINS)
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
    CREATE TABLE customers(customer_id INTEGER PRIMARY KEY,
      customer_name TEXT, email TEXT, city TEXT, segment TEXT,
      signup_date TEXT);
    CREATE TABLE orders(order_id INTEGER PRIMARY KEY,
      customer_id INTEGER, order_ts TEXT, status TEXT,
      total_amount REAL, channel TEXT);
    CREATE TABLE nyc_yellow_taxi(trip_id INTEGER PRIMARY KEY,
      vendor_id INTEGER, tpep_pickup_datetime TEXT,
      tpep_dropoff_datetime TEXT,
      passenger_count INTEGER, trip_distance REAL,
      pu_location_id INTEGER, do_location_id INTEGER,
      payment_type INTEGER, fare_amount REAL, tip_amount REAL,
      total_amount REAL, airport_fee REAL);
    """)
    for i in range(600):
        conn.execute(
            "INSERT INTO nyc_yellow_taxi VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (i + 1, 1 + i % 2, f"2024-01-{1 + i % 28:02d} {i % 24:02d}:15:00",
             f"2024-01-{1 + i % 28:02d} {i % 24:02d}:45:00",
             1 + i % 6, 1.0 + i % 10, 100 + i % 5, 200 + i % 4,
             1 + i % 2, 10.0 + i % 20, 2.0, 15.0 + i % 20,
             1.25 if i % 4 == 0 else 0.0))
    for i in range(1, 61):
        conn.execute("INSERT INTO customers VALUES (?,?,?,?,?,?)",
                     (i, f"C{i}", f"c{i}@x.com",
                      ["Chennai", "Mumbai"][i % 2],
                      ["retail", "wholesale"][i % 2], "2023-01-05"))
        conn.execute("INSERT INTO orders VALUES (?,?,?,?,?,?)",
                     (i, 1 + i % 10, "2024-01-01", "done", 10.0, "web"))
    conn.commit()

    def ask(question, dialect="sqlite"):
        parsed = U.understand(question, catalog, [], [])
        composed = U.compose_sql(parsed, catalog, dialect)
        assert composed is not None, (question, parsed.ambiguities)
        return composed

    # top-N dimension: identity column never joins the grouping
    for question, gold in (
            ("top 10 pickup locations by trips",
             "SELECT pu_location_id, COUNT(*) c FROM nyc_yellow_taxi "
             "GROUP BY 1 ORDER BY c DESC LIMIT 10"),
            ("top 5 dropoff locations by trips",
             "SELECT do_location_id, COUNT(*) c FROM nyc_yellow_taxi "
             "GROUP BY 1 ORDER BY c DESC LIMIT 5"),
            ("top 10 vendors by trips",
             "SELECT vendor_id, COUNT(*) c FROM nyc_yellow_taxi "
             "GROUP BY 1 ORDER BY c DESC LIMIT 10"),
            ("top 10 customers by orders",
             "SELECT c.customer_name, COUNT(*) FROM orders o "
             "JOIN customers c ON o.customer_id = c.customer_id "
             "GROUP BY 1 ORDER BY 2 DESC LIMIT 10")):
        sql, _chart, _expl = ask(question)
        assert "trip_id" not in sql and "order_id" not in sql, sql
        assert sorted(map(str, conn.execute(sql).fetchall())) == \
            _gold(conn, gold), (question, sql)
    # explicit identity grouping still works when named in full
    sql, _c, _e = ask("count by trip id")
    assert "GROUP BY trip_id" in sql, sql

    # peak hour by weekday: grouped subquery, window over aliases;
    # no ungrouped timestamp / aggregate inside the window (the
    # MySQL/TiDB execution failure), sqlite executes to gold rows
    sql, _c, _e = ask("Peak hour by day of week for taxi pickups",
                      dialect="mysql")
    assert "PARTITION BY `day_of_week` ORDER BY `count` DESC" in sql, sql
    assert "PARTITION BY DAYOFWEEK" not in sql, sql
    assert "ORDER BY COUNT(*)" not in sql, sql
    assert "GROUP BY DAYOFWEEK(tpep_pickup_datetime) - 1, " \
        "HOUR(tpep_pickup_datetime)" in sql, sql
    sql, _c, _e = ask("Peak hour by day of week for taxi pickups")
    rows = conn.execute(sql).fetchall()
    assert len(rows) == 7 and all(r[2] >= 1 for r in rows), rows
    sql, _c, _e = ask(
        "top 3 dropoff locations for each pickup location "
        "by trip count", dialect="mysql")
    assert "PARTITION BY `pu_location_id` ORDER BY `count` DESC" \
        in sql, sql

    # redundant HAVING: row-filter threshold reused once only;
    # genuine grouped thresholds keep HAVING
    sql, _c, _e = ask("trips with passenger count more than 3")
    assert "HAVING" not in sql and "passenger_count > 3" in sql, sql
    assert conn.execute(sql).fetchone()[0] == 300
    sql, _c, _e = ask("trips by vendor with passenger count more than 3")
    assert "HAVING" not in sql, sql
    sql, _c, _e = ask("customers per city where count at least 10")
    assert "HAVING COUNT(*) >= 10" in sql, sql
    sql, _c, _e = ask(
        "For each payment type, show trip count, average fare, "
        "total tip, and tip as percentage of fare, only where "
        "trips above 100, sorted by total tip descending")
    assert "HAVING COUNT(*) > 100" in sql, sql

    # chart sanity: single-row percentage -> no chart at all;
    # grouped share pie (x=segment) stays
    _sql, chart, _e = ask(
        "What percentage of trips had airport fee and what was "
        "their average total vs trips without")
    assert chart is None, chart
    _sql, chart, _e = ask("segment wise customer share percent pie chart")
    assert chart == ("pie", "segment", "count"), chart

    # mock direct path agrees on the same classes (mysql dialect)
    lines = ["DIALECT: mysql"]
    for table in catalog.tables:
        cols = [" ".join([c.name, c.data_type]
                         + (["PK"] if c.is_primary_key else []))
                for c in table.columns]
        lines.append(f"TABLE {table.name} ({'; '.join(cols)})")
    lines.append("JOIN orders.customer_id = customers.customer_id")
    prompt = "\n".join(lines)
    result = MockLlmProvider().generate_sql(
        "sys", prompt + "\nQUESTION: top 10 pickup locations by trips")
    assert "trip_id" not in (result.sql or ""), result.sql
    assert "GROUP BY pu_location_id" in result.sql, result.sql
    result = MockLlmProvider().generate_sql(
        "sys", prompt + "\nQUESTION: Peak hour by day of week "
        "for taxi pickups")
    assert "PARTITION BY `day_of_week`" in (result.sql or ""), result.sql
    result = MockLlmProvider().generate_sql(
        "sys", prompt + "\nQUESTION: What percentage of trips had "
        "airport fee and what was their average total vs trips without")
    assert result.chart is None, result.chart


def test_mock_direct_agrees():
    catalog = _catalog(TAXI_SPEC, TAXI_JOINS)
    lines = ["DIALECT: sqlite"]
    for table in catalog.tables:
        cols = [" ".join([c.name, c.data_type]
                         + (["PK"] if c.is_primary_key else []))
                for c in table.columns]
        lines.append(f"TABLE {table.name} ({'; '.join(cols)})")
    for join in catalog.joins:
        lines.append(f"JOIN {join.left_table}.{join.left_column} = "
                     f"{join.right_table}.{join.right_column}")
    prompt = "\n".join(lines)
    conn = _db()
    for question, gold in (
            ("how many trips", "SELECT COUNT(*) FROM rides"),
            ("average fare", "SELECT AVG(fare_amount) FROM rides"),
            ("tip total payment type separate",
             "SELECT payment_type, SUM(tip_amount) FROM rides "
             "GROUP BY 1"),
            ("customers who placed orders",
             "SELECT COUNT(*) FROM customers c WHERE EXISTS "
             "(SELECT 1 FROM orders o "
             "WHERE o.customer_id = c.customer_id)")):
        result = MockLlmProvider().generate_sql(
            "sys", prompt + f"\nQUESTION: {question}")
        assert result.sql, (question, result.explanation)
        rows = conn.execute(result.sql).fetchall()
        assert sorted(map(str, rows)) == _gold(conn, gold), \
            (question, result.sql)
    # chart intent always carries a chart spec (no validate crash)
    result = MockLlmProvider().generate_sql(
        "sys", prompt + "\nQUESTION: monthly trips chart")
    result.validate()
    if result.intent.value == "chart":
        assert result.chart is not None


if __name__ == "__main__":
    run_tests(globals())
