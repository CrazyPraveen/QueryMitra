"""Rollout: tenant isolation, budgets, accuracy gate, onboarding,
synonym learning, dist-cache/scheduler-lock wiring, load harness."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_app, raises, run_tests  # noqa: E402
from ocientai.domain.catalog import GlossaryTerm  # noqa: E402
from ocientai.services.tenants import BudgetExceeded, TenantError  # noqa: E402


def test_tenant_isolation_no_cross_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        a = app.tenants.create("acme-retail")
        b = app.tenants.create("beta-health")
        va, vb = app.tenant_view("acme-retail"), app.tenant_view("beta-health")
        va.run("all")
        # tenant A learns private glossary/example/cache/log entries
        va.store.upsert_term(GlossaryTerm(
            term="acme_secret_metric", definition="private",
            synonyms=["asm"], maps_to="orders.total_amount"))
        va.store.add_example("acme private question?", "SELECT 1",
                             source="feedback")
        va.chat("how many customers are there?")
        # tenant B (not even run-all yet) sees none of it
        assert vb.store.load_catalog() is None
        assert not any("acme" in t.term for t in vb.store.load_glossary())
        assert not vb.store.examples()
        assert not vb.store.history()
        assert not vb.store.golden_questions()
        # default tenant also clean of A's private term
        assert not any("acme_secret" in t.term
                       for t in app.store.load_glossary())
        # auth: right key passes, wrong/missing/unknown rejected
        assert app.tenants.authenticate("acme-retail", a["api_key"]) == "acme-retail"
        with raises(TenantError):
            app.tenants.authenticate("acme-retail", b["api_key"])
        with raises(TenantError):
            app.tenants.authenticate("acme-retail", None)
        with raises(TenantError):
            app.tenants.authenticate("nope-tenant", "x")
        assert app.tenants.authenticate(None, None) == "default"


def test_per_tenant_budgets_enforced():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.tenants.create("tiny-budget",
                           {"daily_questions": 2, "rate_per_minute": 100})
        view = app.tenant_view("tiny-budget")
        view.run("all")
        view.chat("how many customers are there?")
        view.chat("how many orders are there?")
        with raises(BudgetExceeded):
            view.chat("how many products are there?")
        usage = app.tenants.usage_summary("tiny-budget")
        assert usage["questions"] == 2
        # other tenant unaffected
        assert app.chat("how many customers are there?")["rows"]


def test_accuracy_gate_and_onboarding():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp)
        golden = [
            {"question": "how many customers are there?",
             "gold_sql": "SELECT COUNT(*) AS total FROM customers"},
            {"question": "what is the weather today?", "expect": "no_sql"},
        ]
        report = app.onboard("gate-tenant", golden=golden)
        assert report["api_key"].startswith("oa_")
        assert report["accuracy"]["accuracy"] == 1.0, report["accuracy"]
        assert report["accuracy"]["confident_wrong_rate"] == 0.0
        assert report["ready_for_go_live"] is True
        dash = app.tenant_view("gate-tenant").accuracy()
        assert dash["latest"]["accuracy"] == 1.0
        assert dash["golden_questions"] == 2


def test_synonym_learning_from_correction():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        app.tenants.create("wordy-tenant")
        view = app.tenant_view("wordy-tenant")
        view.run("all")
        learned = view.store.learn_synonym("grahak", "customers")
        assert learned["learned"] and "grahak" in learned["synonyms"]
        # learned wording now understood for THIS tenant only
        out = view.chat("how many grahak are there?")
        assert out["rows"] and out["rows"][0][0] == 200, out
        assert not any("grahak" in (t.synonyms or [])
                       for t in app.store.load_glossary())


def test_dist_cache_and_scheduler_lock_wired():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        assert app.engine.dist_cache.backend == "memory"
        first = app.chat("how many customers are there?")
        second = app.chat("how many customers are there?")
        assert second.get("cached") is True
        assert app.engine.dist_cache.stats()["hits"] >= 1
        from ocientai.services.automation import build_scheduler
        scheduler = build_scheduler(app)
        assert scheduler.lock is not None
        assert scheduler.lock.backend == "memory"


def test_loadtest_harness_reports():
    with tempfile.TemporaryDirectory() as tmp:
        app = make_app(tmp, run_all=True)
        from ocientai.services.loadtest import run_loadtest
        report = run_loadtest(app, users=10, questions_per_user=4)
        assert report["total_questions"] == 40
        assert report["errors"] == 0, report
        assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"]
        assert report["cache_hit_rate"] > 0
        assert report["throughput_qps"] > 0


if __name__ == "__main__":
    run_tests(globals())
