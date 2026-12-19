"""OcientAI CLI: init-sample | run-all | run | ask | serve | eval | export-sft | export-dpo | gen-synth."""
import argparse
import json
import os  # noqa: F401  (kept for backwards compatibility)
from collections.abc import Callable
from typing import Any

from ocientai.api.server import App, serve
from ocientai.config import AppConfig, load_config
from ocientai.core.logging_setup import get_logger, setup_logging
from ocientai.services.sample import create_sample_db
from ocientai.core.util import env_get
log = get_logger('cli')

_COMMANDS = ("init-sample", "run-all", "ask", "serve", "eval", "export-sft",
             "export-dpo", "gen-synth", "retrain", "model-status",
             "model-rollback", "drift", "eval-report", "mine-history",
             "history-queue", "history-approve", "history-reject", "selftest",
             "question-analytics", "watch-anomalies", "canary", "mcp", "digest",
             "saved-questions", "osi-export", "hard-examples", "bench",
             "backup", "restore", "schedule", "preflight", "doctor",
             "tenant-create", "tenants", "onboard", "accuracy", "loadtest")


def _register_command_args(p: argparse.ArgumentParser, name: str) -> None:
    """Per-command arguments on top of the shared --db/--adapter."""
    p.add_argument("--db", default="data/sample.db")
    p.add_argument("--adapter", default=None)
    if name == "ask":
        p.add_argument("question")
    if name == "watch-anomalies":
        p.add_argument("--update-baseline", action="store_true")
    if name == "canary":
        p.add_argument("--session", default="")
        p.add_argument("--rollback", action="store_true",
                       help="print config change for instant rollback (canary_percent=0)")
    if name in ("export-sft", "export-dpo"):
        p.add_argument("--out", default=None)
    if name == "retrain":
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--candidate-accuracy", type=float, default=None)
        p.add_argument("--current-accuracy", type=float, default=None)
    if name == "gen-synth":
        p.add_argument("--out-dir", default="training/data")
        p.add_argument("--seed", type=int, default=42)
    if name in ("history-approve", "history-reject"):
        p.add_argument("candidate_id", type=int)
    if name == "serve":
        p.add_argument("--host", default=None)
        p.add_argument("--port", type=int, default=None)
    if name == "bench":
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--no-profile", action="store_true")
    if name in ("backup", "restore"):
        p.add_argument("--out", default="data/ocientai-backup.db")
        p.add_argument("--from", dest="source", default="data/ocientai-backup.db")
    if name in ("tenant-create", "onboard"):
        p.add_argument("tenant_id")
        p.add_argument("--daily-questions", type=int, default=0)
        p.add_argument("--rate-per-minute", type=int, default=600)
    if name == "onboard":
        p.add_argument("--golden", default=None,
                       help="JSONL file: question, gold_sql, expect")
    if name == "accuracy":
        p.add_argument("--tenant", default="default")
        p.add_argument("--run", action="store_true")
    if name == "loadtest":
        p.add_argument("--users", type=int, default=50)
        p.add_argument("--questions-per-user", type=int, default=4)
        p.add_argument("--tenant", default="default")
    if name == "schedule":
        p.add_argument("--run-due", action="store_true",
                       help="run jobs due now (for system cron) instead of listing")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocientai")
    parser.add_argument("--config", default=env_get("CONFIG", "config/app.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name in _COMMANDS:
        _register_command_args(sub.add_parser(name), name)
    refresh = sub.add_parser("refresh")
    refresh.add_argument("scope", choices=["table", "column", "values"])
    refresh.add_argument("table")
    refresh.add_argument("column", nargs="?", default=None)
    refresh.add_argument("--db", default="data/sample.db")
    refresh.add_argument("--adapter", default=None)
    run = sub.add_parser("run")
    run.add_argument("kind", choices=["metadata", "profiling", "glossary", "all"])
    run.add_argument("--db", default="data/sample.db")
    run.add_argument("--adapter", default=None)
    return parser


def _print_json(payload: Any, *, default_str: bool = False) -> None:
    print(json.dumps(payload, indent=2,
                     default=str if default_str else None))


# --- commands that run without constructing App ---
def _cmd_selftest(args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.selftest import run_selftest
    result = run_selftest(".")
    raise SystemExit(0 if result["summary"]["ok"] else 1)


def _cmd_init_sample(args: argparse.Namespace, config: AppConfig) -> None:
    print("sample db:", create_sample_db(args.db))


def _cmd_serve(args: argparse.Namespace, config: AppConfig) -> None:
    serve(config, args.db, args.host or config.server_host,
          args.port or config.server_port, args.adapter)


def _cmd_gen_synth(args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.synthdata import generate_dataset
    _print_json(generate_dataset(args.db, args.out_dir, args.seed))


def _cmd_retrain(args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services import retrain as retrain_svc
    from ocientai.services.store import Store
    _print_json(retrain_svc.run_retrain(
        config, Store(config.store_path), args.db, dry_run=args.dry_run,
        candidate_accuracy=args.candidate_accuracy,
        current_accuracy=args.current_accuracy), default_str=True)


def _cmd_model_registry(args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services import retrain as retrain_svc
    registry = retrain_svc.ModelRegistry(
        retrain_svc._settings(config)["registry_dir"])
    _print_json(registry.rollback() if args.command == "model-rollback"
                else registry.data, default_str=True)


_PRE_APP_HANDLERS: dict[str, Callable[[argparse.Namespace, AppConfig], None]] = {
    "selftest": _cmd_selftest,
    "init-sample": _cmd_init_sample,
    "serve": _cmd_serve,
    "gen-synth": _cmd_gen_synth,
    "retrain": _cmd_retrain,
    "model-status": _cmd_model_registry,
    "model-rollback": _cmd_model_registry,
}


# --- commands that need a constructed App ---
def _cmd_bench(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.bench import run_bench
    _print_json(run_bench(app, repeats=args.repeats,
                          profile=not args.no_profile), default_str=True)


def _cmd_schedule(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.automation import build_scheduler
    scheduler = build_scheduler(app)
    if args.run_due:
        _print_json(scheduler.run_due(), default_str=True)
    else:
        _print_json({name: expr for name, (expr, _fn)
                     in scheduler.jobs.items()})


def _cmd_watch_anomalies(app: App, args: argparse.Namespace,
                         config: AppConfig) -> None:
    from ocientai.services.watcher import check_anomalies
    _print_json(check_anomalies(app.adapter, app.store, config,
                                update_baseline=args.update_baseline),
                default_str=True)


def _cmd_canary(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services import future as future_svc
    out = future_svc.canary_resolve(config, args.session)
    if args.rollback:
        out["rollback"] = "set [future] canary_percent = 0 in config/app.toml (instant)"
    _print_json(out, default_str=True)


def _cmd_digest(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.audit import report_digest
    print(report_digest(app.store, config)["digest_markdown"])


def _cmd_osi_export(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.audit import export_osi_yaml
    print(export_osi_yaml(app.store.load_catalog(), app.store.load_glossary(),
                          app.store.load_metrics()))


def _cmd_hard_examples(app: App, args: argparse.Namespace,
                       config: AppConfig) -> None:
    from ocientai.services.audit import mine_hard_examples
    _print_json(mine_hard_examples(app.store), default_str=True)


def _cmd_history_decide(app: App, args: argparse.Namespace,
                        config: AppConfig) -> None:
    _print_json(app.store.decide_history_candidate(
        args.candidate_id, approve=args.command == "history-approve"),
        default_str=True)


def _cmd_export(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services import finetune
    if args.command == "export-sft":
        out = args.out or "data/sft.jsonl"
        count = finetune.export_sft_dataset(app.store, out)
    else:
        out = args.out or "data/dpo.jsonl"
        count = finetune.export_dpo_dataset(app.store, out)
    _print_json({"dataset": out, "rows": count, **finetune.dataset_stats(out)})


def _cmd_eval(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.eval import grow_golden, run_eval
    _print_json(run_eval(app, grow_golden(app.store)), default_str=True)


def _cmd_drift(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.services.drift import check_drift
    _print_json(check_drift(app.adapter, app.store, config), default_str=True)


def _cmd_eval_report(app: App, args: argparse.Namespace,
                     config: AppConfig) -> None:
    from ocientai.services.eval import regression_report
    _print_json(regression_report(app.store), default_str=True)


def _cmd_mcp(app: App, args: argparse.Namespace, config: AppConfig) -> None:
    from ocientai.mcp_server import serve_stdio
    serve_stdio(app)


def _cmd_tenant(app, args, config):
    budgets = {"daily_questions": args.daily_questions,
               "rate_per_minute": args.rate_per_minute}
    if args.command == "tenant-create":
        _print_json(app.tenants.create(args.tenant_id, budgets))
    else:
        golden = None
        if args.golden:
            golden = [json.loads(l) for l in open(args.golden) if l.strip()]
        _print_json(app.onboard(args.tenant_id, budgets, golden),
                    default_str=True)


def _cmd_accuracy(app, args, config):
    _print_json(app.tenant_view(args.tenant).accuracy(run=args.run),
                default_str=True)


def _cmd_loadtest(app, args, config):
    from ocientai.services.loadtest import run_loadtest
    _print_json(run_loadtest(app, users=args.users,
                             questions_per_user=args.questions_per_user,
                             tenant_id=args.tenant), default_str=True)


_APP_HANDLERS: dict[str, Callable[[App, argparse.Namespace, AppConfig], None]] = {
    "tenant-create": _cmd_tenant,
    "onboard": _cmd_tenant,
    "tenants": lambda app, args, config: _print_json(app.tenants.list()),
    "accuracy": _cmd_accuracy,
    "loadtest": _cmd_loadtest,
    "bench": _cmd_bench,
    "backup": lambda app, args, config: _print_json(app.store.backup(args.out)),
    "restore": lambda app, args, config: _print_json(app.store.restore(args.source)),
    "schedule": _cmd_schedule,
    "mcp": _cmd_mcp,
    "watch-anomalies": _cmd_watch_anomalies,
    "canary": _cmd_canary,
    "digest": _cmd_digest,
    "saved-questions": lambda app, args, config: _print_json(
        app.store.saved_questions(), default_str=True),
    "osi-export": _cmd_osi_export,
    "hard-examples": _cmd_hard_examples,
    "mine-history": lambda app, args, config: _print_json(
        app.mine_history(), default_str=True),
    "history-queue": lambda app, args, config: _print_json(
        app.store.history_candidates(), default_str=True),
    "history-approve": _cmd_history_decide,
    "history-reject": _cmd_history_decide,
    "refresh": lambda app, args, config: _print_json(
        app.refresh(args.scope, args.table, args.column), default_str=True),
    "run-all": lambda app, args, config: _print_json(app.run("all")),
    "run": lambda app, args, config: _print_json(app.run(args.kind)),
    "ask": lambda app, args, config: _print_json(
        app.engine.ask(args.question), default_str=True),
    "export-sft": _cmd_export,
    "export-dpo": _cmd_export,
    "eval": _cmd_eval,
    "drift": _cmd_drift,
    "question-analytics": lambda app, args, config: _print_json(
        app.store.question_analytics(), default_str=True),
    "eval-report": _cmd_eval_report,
    "preflight": lambda app, args, config: _print_json(
        app.preflight(), default_str=True),
    "doctor": lambda app, args, config: _print_json(
        app.preflight(), default_str=True),
}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging()
    config = load_config(args.config)
    log.info('command=%s', args.command)
    pre_app = _PRE_APP_HANDLERS.get(args.command)
    if pre_app is not None:
        pre_app(args, config)
        return
    handler = _APP_HANDLERS.get(args.command)
    if handler is None:
        log.warning("no handler registered for command %r", args.command)
        return
    handler(App(config, args.db, args.adapter), args, config)


if __name__ == "__main__":
    main()
