"""Sample Ocient-like dataset: time-series orders/customers/products/events."""
import random
import sqlite3
from pathlib import Path

CITIES = ["Chennai", "Coimbatore", "Bengaluru", "Mumbai", "Delhi", "Hyderabad"]
SEGMENTS = ["retail", "wholesale", "enterprise"]
STATUSES = ["completed", "completed", "completed", "pending", "cancelled", "refunded"]
CATEGORIES = ["electronics", "apparel", "grocery", "furniture"]


def create_sample_db(path: str, seed: int = 42) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    conn.executescript("""
    DROP TABLE IF EXISTS order_items; DROP TABLE IF EXISTS orders;
    DROP TABLE IF EXISTS customers; DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS events;
    CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, customer_name TEXT, email TEXT,
        city TEXT, segment TEXT, signup_date TEXT);
    CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT, unit_price REAL);
    CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(customer_id),
        order_ts TEXT, status TEXT, total_amount REAL, channel TEXT);
    CREATE TABLE order_items (order_id INTEGER REFERENCES orders(order_id),
        product_id INTEGER REFERENCES products(product_id), quantity INTEGER, line_amount REAL);
    CREATE TABLE events (event_id INTEGER PRIMARY KEY, customer_id INTEGER, event_ts TEXT,
        event_type TEXT, device TEXT);
    CREATE INDEX idx_orders_ts ON orders(order_ts);
    CREATE INDEX idx_orders_customer ON orders(customer_id);
    """)
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)",
                     [(i, f"Customer {i}", f"customer{i}@example.com", rng.choice(CITIES),
                       rng.choice(SEGMENTS), f"2025-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}")
                      for i in range(1, 201)])
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)",
                     [(i, f"Product {i}", rng.choice(CATEGORIES), round(rng.uniform(99, 49999), 2))
                      for i in range(1, 51)])
    orders, items, events = [], [], []
    for oid in range(1, 2001):
        ts = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {rng.randint(0,23):02d}:00:00"
        orders.append((oid, rng.randint(1, 200), ts, rng.choice(STATUSES),
                       round(rng.uniform(199, 99999), 2), rng.choice(["app", "web", "store"])))
        for _ in range(rng.randint(1, 3)):
            items.append((oid, rng.randint(1, 50), rng.randint(1, 5), round(rng.uniform(99, 20000), 2)))
    for eid in range(1, 5001):
        events.append((eid, rng.randint(1, 200),
                       f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {rng.randint(0,23):02d}:00:00",
                       rng.choice(["login", "view", "click", "purchase", "logout"]),
                       rng.choice(["android", "ios", "web"])))
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    conn.executemany("INSERT INTO events VALUES (?,?,?,?,?)", events)
    conn.commit()
    conn.close()
    return path
