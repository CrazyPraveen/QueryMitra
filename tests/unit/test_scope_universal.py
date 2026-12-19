"""Universal DB AI Scope Guard: DB discovery/retrieval/analytics/
SQL-gen/explain/quality/viz/reporting/troubleshooting are IN-scope
routed; mutation/admin/backup/external/general are out."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, run_tests

CASES = [
    ("what tables are there", "database_discovery", False),
    ("how many customers by city", "data_retrieval", True),
    ("revenue trend by month", "advanced_analytics", True),
    ("give me sql for top 5 cities by customers", "sql_generation", True),
    ("explain this query", "sql_explain", False),
    ("duplicate customers check", "data_quality", True),
    ("chart revenue by city", "visualization", True),
    ("why is the result empty", "troubleshooting", False),
    ("delete customers from chennai", "mutation_ddl", False),
    ("update orders set status completed", "mutation_ddl", False),
    ("backup the database", "backup_ha", False),
    ("send an email to customers", "external_actions", False),
    ("grant access to a user", "admin_ops", False),
    ("what is the weather today", "general_topics", False),
    ("hi", "conversation", False),
]

def test_universal_routing():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        for question, route, has_sql in CASES:
            out = app.engine.ask(question)
            assert out.get("route") == route, (question, out.get("route"))
            assert bool(out.get("sql")) == has_sql, (question, out.get("sql"))

def test_scope_config_sections():
    import tomllib
    root = Path(__file__).resolve().parents[2]
    cfg = tomllib.loads((root / "config" / "scope.toml").read_text())
    for section in ("universal", "route", "conversation_intents",
                    "logical_ops", "temporal", "context", "ambiguity",
                    "multilingual", "security", "execution", "routing",
                    "outcomes", "fallback", "observability"):
        assert section in cfg, section
    # original rules preserved
    assert cfg["greeting_regex"] and cfg["data_words"]
    labels = {e["label"] for e in cfg["out_of_scope"]}
    assert {"weather", "mutation/DDL", "admin ops", "backup/HA",
            "external actions"} <= labels

if __name__ == "__main__":
    run_tests(globals())
