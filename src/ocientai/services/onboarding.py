"""Per-business onboarding: create tenant -> preflight -> Run All ->
golden questions -> >=98% accuracy gate (correct clarifications count).

A tenant that fails the gate is created but flagged NOT ready for
go-live; the report lists failing golden cases to fix (glossary,
metrics, synonyms, examples) before re-running.
"""
from __future__ import annotations

from ocientai.core.logging_setup import get_logger

log = get_logger("onboarding")


def onboard_tenant(app, tenant_id: str, budgets: dict | None = None,
                   golden: list[dict] | None = None,
                   gate: float = 0.98, run_all: bool = True) -> dict:
    created = app.tenants.create(tenant_id, budgets=budgets)
    view = app.tenant_view(created["tenant_id"])
    report: dict = {"tenant_id": created["tenant_id"],
                    "api_key": created["api_key"],
                    "budgets": created["budgets"]}
    report["preflight"] = view.preflight()
    if run_all:
        report["run_all"] = view.run("all")
        report["preflight_after"] = view.preflight()
    for case in golden or []:
        view.store.add_golden(case["question"], case.get("gold_sql"),
                              case.get("expect", "rows"))
    if golden:
        from ocientai.services import accuracy as acc
        report["accuracy"] = acc.run_golden(
            view.engine, view.store, view.adapter, view.config, gate=gate)
        report["ready_for_go_live"] = bool(
            report["accuracy"]["gate_passed"]
            and report["accuracy"]["confident_wrong_rate"] <= 0.005)
    else:
        report["ready_for_go_live"] = False
        report["next"] = ("add 50-100 golden questions (known answers) and "
                          "run accuracy gate >=98% before go-live")
    log.info("onboarded tenant=%s ready=%s", tenant_id,
             report["ready_for_go_live"])
    return report
