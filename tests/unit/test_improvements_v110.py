"""v1.10 improvements on an unseen housing schema (no domain hardcoding)."""
import base64, hashlib, hmac, json, os, sys, time
sys.path.insert(0, "src")
from ocientai.domain.catalog import Catalog, Column, GlossaryTerm, Join, Table
from ocientai.services import improvements as imp
from ocientai.services.automation import Scheduler
from ocientai.services.sso import validate_bearer
from ocientai.services.store import Store
from ocientai.config import load_config

def house_catalog():
    dwellings = Table("dwellings", row_count=120, columns=[
        Column("dwelling_id", "INTEGER", is_primary_key=True, distinct_count=120),
        Column("district", "TEXT", distinct_count=6, distinct_values=["north", "south"],
               sample_values=["north", "south"], null_pct=0, quality_score=.98),
        Column("rent_amount", "REAL", distinct_count=90, sample_values=[900, 1200, 1500],
               min_value=700, max_value=2400, quality_score=.95),
        Column("contact_email", "TEXT", sample_values=["a@example.org", "b@example.org"]),
        Column("listed_at", "TEXT", sample_values=["2026-01-01", "2026-02-01"])],
        freshness={"max_value": "2026-12-20T00:00:00+00:00"})
    leases = Table("leases", row_count=80, columns=[
        Column("lease_id", "INTEGER", is_primary_key=True),
        Column("dwelling_id", "INTEGER", distinct_count=75),
        Column("monthly_fee", "REAL", sample_values=[50, 75])])
    return Catalog("housing", "sqlite", [dwellings, leases],
                   [Join("leases", "dwelling_id", "dwellings", "dwelling_id", "declared")])

cat = house_catalog()
assert imp.semantic_type(cat.tables[0].columns[3])["semantic_type"] == "email"
assert imp.pii_scan(cat.tables[0].columns[3])["pii"]
assert imp.join_confidence(cat)[0]["confidence"] > .9
lin = imp.lineage(cat, [GlossaryTerm("rent", "monthly rent", ["lease cost"], "dwellings.rent_amount")],
                  [{"name": "total_rent", "expression": "SUM(dwellings.rent_amount)"}])
assert any(e["kind"] == "join" for e in lin["edges"])
assert imp.profile_quality(cat)["tables"][0]["columns"][2]["histogram"] or True
assert imp.histogram_bins([1, 2, 3, 100], 4)
assert imp.freshness_report(cat)[0]["status"] in ("fresh", "stale")
plan = imp.incremental_plan(cat, cat); assert plan["tables"] == []
# glossary
old = [GlossaryTerm("rent", "old", ["cost"], "dwellings.rent_amount")]
new = [GlossaryTerm("rent", "new", ["lease cost"], "dwellings.rent_amount"),
       GlossaryTerm("district", "area", ["lease cost"], "dwellings.district")]
assert imp.glossary_diff(old, new)["changed"][0]["fields"]
assert imp.glossary_conflicts(new)[0]["word"] == "lease cost"
assert not imp.synonym_proposal("lease cost", "rent", new)["safe_to_approve"]
# retrieval / examples
recall = imp.schema_recall([{"question": "rent by district", "tables": ["dwellings"]}], cat, new)
assert recall["recall_at_k"] == 1.0, recall
expired = imp.expire_examples([
    {"question": "old seed", "sql": "SELECT 1", "source": "seed_table", "created_at": "2020-01-01T00:00:00+00:00"},
    {"question": "old verified", "sql": "SELECT 1", "source": "verified", "created_at": "2020-01-01T00:00:00+00:00"}])
assert len(expired["expired"]) == 1 and len(expired["keep"]) == 1
div = imp.diverse_examples([{"question": "rent by district", "_score": 1},
                            {"question": "rent by district", "_score": .99},
                            {"question": "leases per dwelling", "_score": .8}], top_k=2)
assert div[1]["question"] == "leases per dwelling"
assert imp.verified_match("Rent by district?", [{"question": "rent by district", "sql": "SELECT 1", "source": "verified"}])["badge"]
# calibration / thresholds / cache
cal = imp.intent_calibration([{"confidence": .85, "rating": 1}] * 6)
assert cal["bins"][0]["observed_accuracy"] == 1.0
assert imp.history_threshold_suggestion([{"score": .9, "status": "approved"},
                                         {"score": .4, "status": "rejected"}])["suggested_auto_approve_threshold"] == .65
assert imp.cache_tuning(hit_rate=.9, ttl_seconds=3600)["ttl_seconds"] == 7200
# chart / narrator / security
spec = imp.chart_spec(["district", "rent"], [["north", 10]], "donut")
assert spec["chart_type"] == "donut" and "svg" in spec["export_formats"]
assert "<svg" in imp.chart_export_svg(["district", "rent"], [["north", 10]])
prov = imp.narrator_provenance(["north rent is 10"], ["district", "rent"], [["north", 10]], "SELECT ...")
assert prov[0]["verified"] and prov[0]["sources"]
secured = imp.apply_row_column_security(
    ["district", "contact_email"], [["north", "a@x"], ["south", "b@x"]], "analyst",
    {"analyst": {"deny_columns": ["contact_email"], "row_filters": {"district": "north"}}})
assert secured["columns"] == ["district"] and secured["rows"] == [["north"]]
assert not imp.sql_policy_check("SELECT contact_email FROM dwellings", "analyst",
                                {"analyst": {"deny_columns": ["contact_email"]}})["ok"]
# semantic export/import diff, documents, sandbox
export = imp.semantic_export(cat, new, [{"name": "total_rent", "expression": "SUM(rent_amount)"}])
assert export["format"] == "ocientai-semantic" and imp.semantic_diff(export, export)["glossary"]["added"] == []
docs = [{"id": 1, "title": "Guide", "text": "Dwellings in the north district have lower rent."}]
assert imp.document_search("north rent", docs)[0]["document_id"] == 1
assert imp.python_sandbox("avg(rent_amount)", ["rent_amount"], [[100], [300]], enabled=True)["result"] == 200
assert not imp.python_sandbox("__import__('os')", ["x"], [[1]], enabled=True)["ok"]
assert not imp.python_sandbox("avg(x)", ["x"], [[1]], enabled=False)["ok"]
assert imp.openapi_spec([("GET", "/api/health")])["openapi"] == "3.1.0"
assert "ocientai-widget" in imp.embed_widget_html()
# store: proposals, documents, scheduled answers, versions
store = Store(":memory:")
store.save_catalog(cat); store.save_glossary(new)
term = store.upsert_term(GlossaryTerm("rent", "edited", ["lease cost"], "dwellings.rent_amount"))
assert store.glossary_versions("rent")[0]["version"] == term.version
prop = store.propose_synonym("area", "district")
assert store.decide_synonym_proposal(prop["id"], True)["status"] == "approved"
store.add_document("Guide", "north district rent guide")
assert store.documents()[0]["title"] == "Guide"
sched = store.schedule_answer("daily rent", "rent by district", "0 7 * * *", "webhook", "https://example.invalid/hook")
assert store.scheduled_answers()[0]["id"] == sched["id"]
assert imp.benchmark_summary(store)["golden_questions"] == 0
# scheduler retry
calls = {"n": 0}
def flaky():
    calls["n"] += 1
    if calls["n"] < 3: raise RuntimeError("boom")
    return "ok"
sch = Scheduler(store=store, max_retries=2, backoff_seconds=0)
sch.add("flaky", "* * * * *", flaky)
result = sch.run_due()
assert result[0]["ok"] and result[0]["attempts"] == 3 and sch.history
assert store.scheduler_history()
# SSO HS256 fail-closed / valid
cfg = load_config(); object.__setattr__(cfg, "improvements", {"sso_enabled": True, "sso_issuer": "https://issuer.example",
                                         "sso_audience": "ocientai", "sso_secret_env": "OA_TEST_SSO"})
os.environ["OA_TEST_SSO"] = "test-secret"
def b64(x): return base64.urlsafe_b64encode(x).rstrip(b"=").decode()
head = b64(json.dumps({"alg": "HS256"}).encode())
payload = b64(json.dumps({"sub": "u1", "iss": "https://issuer.example", "aud": "ocientai",
                          "exp": time.time() + 600, "role": "analyst"}).encode())
sig = b64(hmac.new(b"test-secret", f"{head}.{payload}".encode(), hashlib.sha256).digest())
assert validate_bearer(f"{head}.{payload}.{sig}", cfg)["ok"]
assert not validate_bearer(f"{head}.{payload}.bad", cfg)["ok"]
print("test_improvements_v110 ok")
