"""Generate eval/questions_multiturn.jsonl: 100 multi-turn sequences.

Each case: turns asked in one session; final turn scored against
gold_sql rows (+ chart_type / followup flag when set). Follow-ups
(break down / by X / only / exclude / top N / chart it / same but /
why / details / more / remove filters / again) must inherit the
previous turn's entity/measure/filters and never be scope-rejected.
"""
import json
from pathlib import Path

CASES = []
def add(cat, turns, gold, chart=None, intent=None):
    case = {"category": cat, "turns": turns, "gold_sql": gold,
            "expect": "rows"}
    if chart:
        case["chart_type"] = chart
    if intent:
        case["intent"] = intent
    CASES.append(case)

CITY = "SELECT city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count DESC"
SEG = "SELECT segment, COUNT(*) AS count FROM customers GROUP BY segment ORDER BY count DESC"
OSTAT = "SELECT status, COUNT(*) AS count FROM orders GROUP BY status ORDER BY count DESC"
OCHAN = "SELECT channel, COUNT(*) AS count FROM orders GROUP BY channel ORDER BY count DESC"
REVCITY = ("SELECT d.city AS city, SUM(m.total_amount) AS total FROM orders m "
           "JOIN customers d ON m.customer_id=d.customer_id GROUP BY d.city "
           "ORDER BY total DESC")

# breakdown generic (suggested chip) — 15
for base, gold in [
    ("How many customers?", CITY), ("How many orders?", OCHAN),
    ("How many products?", "SELECT category, COUNT(*) AS count FROM products GROUP BY category ORDER BY count DESC"),
    ("How many events?", "SELECT device, COUNT(*) AS count FROM events GROUP BY device ORDER BY count DESC"),
    ("Total revenue", "SELECT channel, SUM(total_amount) AS total FROM orders GROUP BY channel ORDER BY total DESC"),
]:
    for fu in ("Break this down by a dimension", "details", "drill down"):
        add("breakdown", [base, fu], gold)
# dimension switch — 15
for base, fu, gold in [
    ("Orders by status", "by channel", OCHAN),
    ("Orders by channel", "by status", OSTAT),
    ("Customers by segment", "what about city", CITY),
    ("Customers by city", "how about segment", SEG),
    ("Revenue by city", "by segment",
     "SELECT d.segment AS segment, SUM(m.total_amount) AS total FROM orders m JOIN customers d ON m.customer_id=d.customer_id GROUP BY d.segment ORDER BY total DESC"),
    ("How many orders?", "by status", OSTAT),
    ("How many customers?", "by segment", SEG),
    ("Total revenue", "by status",
     "SELECT status, SUM(total_amount) AS total FROM orders GROUP BY status ORDER BY total DESC"),
    ("Orders by status", "split by channel", OCHAN),
    ("Customers by city", "group by segment", SEG),
    ("How many events?", "by event type",
     "SELECT event_type, COUNT(*) AS count FROM events GROUP BY event_type ORDER BY count DESC"),
    ("How many products?", "by category",
     "SELECT category, COUNT(*) AS count FROM products GROUP BY category ORDER BY count DESC"),
    ("Revenue by channel", "by status",
     "SELECT status, SUM(total_amount) AS total FROM orders GROUP BY status ORDER BY total DESC"),
    ("Orders by channel", "what about status", OSTAT),
    ("Customers by segment", "by city", CITY),
]:
    add("dimension", [base, fu], gold)
# only / exclude — 20
for base, fu, gold in [
    ("Customers by city", "only Chennai",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city='Chennai' GROUP BY city"),
    ("Customers by city", "only Mumbai",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city='Mumbai' GROUP BY city"),
    ("Orders by status", "only completed",
     "SELECT status, COUNT(*) AS count FROM orders WHERE status='completed' GROUP BY status"),
    ("Orders by channel", "only app",
     "SELECT channel, COUNT(*) AS count FROM orders WHERE channel='app' GROUP BY channel"),
    ("Revenue by city", "only Delhi",
     REVCITY.replace("GROUP BY", "WHERE d.city='Delhi' GROUP BY")),
    ("Customers by segment", "only retail",
     "SELECT segment, COUNT(*) AS count FROM customers WHERE segment='retail' GROUP BY segment"),
    ("Orders by channel", "exclude web",
     "SELECT channel, COUNT(*) AS count FROM orders WHERE channel NOT IN ('web') GROUP BY channel ORDER BY count DESC"),
    ("Customers by city", "exclude Chennai",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city NOT IN ('Chennai') GROUP BY city ORDER BY count DESC"),
    ("Customers by city", "exclude Chennai and Mumbai",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city NOT IN ('Chennai','Mumbai') GROUP BY city ORDER BY count DESC"),
    ("Orders by status", "exclude cancelled",
     "SELECT status, COUNT(*) AS count FROM orders WHERE status NOT IN ('cancelled') GROUP BY status ORDER BY count DESC"),
    ("Revenue by city", "exclude Bengaluru",
     REVCITY.replace("GROUP BY", "WHERE d.city NOT IN ('Bengaluru') GROUP BY")),
    ("Customers by city", "without Chennai",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city NOT IN ('Chennai') GROUP BY city ORDER BY count DESC"),
    ("Revenue by city", "same but only Mumbai",
     REVCITY.replace("GROUP BY", "WHERE d.city='Mumbai' GROUP BY")),
    ("Orders by status", "same but only pending",
     "SELECT status, COUNT(*) AS count FROM orders WHERE status='pending' GROUP BY status"),
    ("Customers by city", "just Delhi",
     "SELECT city, COUNT(*) AS count FROM customers WHERE city='Delhi' GROUP BY city"),
    ("Orders by channel", "only store",
     "SELECT channel, COUNT(*) AS count FROM orders WHERE channel='store' GROUP BY channel"),
    ("Customers by segment", "exclude retail",
     "SELECT segment, COUNT(*) AS count FROM customers WHERE segment NOT IN ('retail') GROUP BY segment ORDER BY count DESC"),
    ("Revenue by status", "only completed",
     "SELECT status, SUM(total_amount) AS total FROM orders WHERE status='completed' GROUP BY status"),
    ("How many customers?", "only Chennai",
     "SELECT COUNT(*) AS total FROM customers WHERE city='Chennai'"),
    ("How many orders?", "only completed",
     "SELECT COUNT(*) AS total FROM orders WHERE status='completed'"),
]:
    add("filter", [base, fu], gold)
# top/bottom N — 15
for base, fu, gold in [
    ("Revenue by city", "top 3", REVCITY + " LIMIT 3"),
    ("Revenue by city", "bottom 2",
     REVCITY.replace("total DESC", "total ASC") + " LIMIT 2"),
    ("Customers by city", "top 2", CITY + " LIMIT 2"),
    ("Orders by status", "top 2", OSTAT + " LIMIT 2"),
    ("Orders by channel", "top 1", OCHAN + " LIMIT 1"),
    ("Top 5 cities and customers count in it. give as graph pie chart",
     "top 3", CITY + " LIMIT 3"),
    ("Customers by segment", "bottom 1",
     SEG.replace("count DESC", "count ASC") + " LIMIT 1"),
    ("Revenue by status", "top 2",
     "SELECT status, SUM(total_amount) AS total FROM orders GROUP BY status ORDER BY total DESC LIMIT 2"),
    ("How many customers?", "by city", CITY),
    ("Customers by city", "first 3", CITY + " LIMIT 3"),
    ("Orders by status", "last 2",
     OSTAT.replace("count DESC", "count ASC") + " LIMIT 2"),
    ("Revenue by city", "top 1", REVCITY + " LIMIT 1"),
    ("Customers by city", "top 10", CITY + " LIMIT 10"),
    ("Orders by channel", "bottom 1",
     OCHAN.replace("count DESC", "count ASC") + " LIMIT 1"),
    ("Top 3 cities by customers count", "top 5", CITY + " LIMIT 5"),
]:
    add("top_n", [base, fu], gold,
        chart="pie" if "pie" in base else None)
# chart it — 15
for base, fu, gold, chart in [
    ("How many customers?", "chart it as pie", CITY, "pie"),
    ("Orders by status", "chart it", OSTAT, "bar"),
    ("Revenue by city", "give as pie chart", REVCITY, "pie"),
    ("Customers by segment", "graph it", SEG, "bar"),
    ("How many orders?", "chart it as bar", OCHAN, "bar"),
    ("Orders by channel", "as a pie chart", OCHAN, "pie"),
    ("Customers by city", "show as chart", CITY, "bar"),
    ("Revenue by status", "chart it as pie",
     "SELECT status, SUM(total_amount) AS total FROM orders GROUP BY status ORDER BY total DESC", "pie"),
    ("How many products?", "chart it",
     "SELECT category, COUNT(*) AS count FROM products GROUP BY category ORDER BY count DESC", "bar"),
    ("Customers by city", "pie chart please", CITY, "pie"),
    ("Orders by status", "line chart", OSTAT, "line"),
    ("Total revenue", "chart it as pie",
     "SELECT channel, SUM(total_amount) AS total FROM orders GROUP BY channel ORDER BY total DESC", "pie"),
    ("Customers by segment", "donut chart", SEG, "pie"),
    ("How many events?", "graph it as bar",
     "SELECT device, COUNT(*) AS count FROM events GROUP BY device ORDER BY count DESC", "bar"),
    ("Revenue by city", "bar chart", REVCITY, "bar"),
]:
    add("chart", [base, fu], gold, chart=chart)
# why / again / more / remove filters / chains — 20
add("explain", ["Revenue by city", "why?"], REVCITY, intent="explain")
add("explain", ["How many customers?", "explain"],
    "SELECT COUNT(*) AS total FROM customers", intent="explain")
add("again", ["How many customers?", "again"],
    "SELECT COUNT(*) AS total FROM customers")
add("again", ["Orders by status", "refresh"], OSTAT)
add("more", ["Top 2 products by revenue", "more"],
    "SELECT e.product_name, SUM(m.line_amount) AS total FROM products e "
    "JOIN order_items m ON e.product_id=m.product_id "
    "GROUP BY e.product_name ORDER BY total DESC LIMIT 4")
add("more", ["Customers by city", "top 2", "more"], CITY + " LIMIT 4")
add("more", ["Revenue by city", "top 1", "show more"], REVCITY + " LIMIT 2")
add("remove_filters", ["Orders by status", "only completed",
                       "remove filters"], OSTAT)
add("remove_filters", ["Customers by city", "exclude Chennai",
                       "clear filters"], CITY)
add("chain", ["How many customers?", "Break this down by a dimension",
              "only Chennai"],
    "SELECT city, COUNT(*) AS count FROM customers WHERE city='Chennai' GROUP BY city")
add("chain", ["Top 5 cities and customers count in it. give as graph pie chart",
              "exclude Chennai"], CITY.replace(
        "GROUP BY", "WHERE city NOT IN ('Chennai') GROUP BY") + " LIMIT 5",
    chart="pie")
add("chain", ["Revenue by city", "top 3", "chart it as pie"],
    REVCITY + " LIMIT 3", chart="pie")
add("chain", ["Orders by status", "by channel", "only app"],
    "SELECT channel, COUNT(*) AS count FROM orders WHERE channel='app' GROUP BY channel")
add("chain", ["How many orders?", "by status", "top 2"], OSTAT + " LIMIT 2")
add("chain", ["Customers by city", "only Chennai", "why?"],
    "SELECT city, COUNT(*) AS count FROM customers WHERE city='Chennai' GROUP BY city",
    intent="explain")
add("chain", ["Total revenue", "by month"],
    "SELECT substr(CAST(order_ts AS TEXT),1,7) AS period, "
    "SUM(total_amount) AS total FROM orders GROUP BY period ORDER BY period")
add("chain", ["How many customers?", "chart it as pie", "top 3"],
    CITY + " LIMIT 3", chart="pie")
add("chain", ["Orders by channel", "exclude web", "top 1"],
    "SELECT channel, COUNT(*) AS count FROM orders "
    "WHERE channel NOT IN ('web') GROUP BY channel ORDER BY count DESC LIMIT 1")
add("chain", ["Revenue by city", "exclude Chennai and Mumbai"],
    REVCITY.replace("GROUP BY",
                    "WHERE d.city NOT IN ('Chennai','Mumbai') GROUP BY"))
add("chain", ["Customers by segment", "details"],
    "SELECT city, COUNT(*) AS count FROM customers GROUP BY city ORDER BY count DESC")

assert len(CASES) == 100, len(CASES)
out = Path(__file__).with_name("questions_multiturn.jsonl")
out.write_text("\n".join(json.dumps(c) for c in CASES) + "\n")
print(f"wrote {len(CASES)} -> {out}")
