"""OcientAI CLI: init-sample | run-all | run | ask | serve | eval | export-sft | export-dpo | gen-synth."""
import argparse
import json
import os

from ocientai.api.server import App, serve
from ocientai.config import load_config
from ocientai.core.logging_setup import get_logger, setup_logging
from ocientai.services.sample import create_sample_db
from ocientai.core.util import env_get
log = get_logger('cli')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocientai")
    parser.add_argument("--config", default=env_get("CONFIG", "config/app.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init-sample", "run-all", "ask", "serve", "eval", "export-sft", "export-dpo", "gen-synth", "retrain", "model-status", "model-rollback", "drift", "eval-report", "mine-history", "history-queue", "history-approve", "history-reject", "selftest", "question-analytics", "watch-anomalies", "canary", "mcp", "digest", "saved-questions", "osi-export", "hard-examples", "bench", "backup", "restore", "schedule"):
        p = sub.add_parser(name)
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
        if name == "schedule":
            p.add_argument("--run-due", action="store_true",
                           help="run jobs due now (for system cron) instead of listing")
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


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging()
    config = load_config(args.config)
    log.info('command=%s', args.command)

    if args.command == "selftest":
        from ocientai.services.selftest import run_selftest
        result = run_selftest(".")
        raise SystemExit(0 if result["summary"]["ok"] else 1)
    if args.command == "init-sample":
        print("sample db:", create_sample_db(args.db))
        return
    if args.command == "serve":
        serve(config, args.db, args.host or config.server_host,
              args.port or config.server_port, args.adapter)
        return
    if args.command == "gen-synth":
        from ocientai.services.synthdata import generate_dataset
        print(json.dumps(generate_dataset(args.db, args.out_dir, args.seed), indent=2))
        return
    if args.command in ("retrain", "model-status", "model-rollback"):
        from ocientai.services import retrain as retrain_svc
        from ocientai.services.store import Store
        if args.command == "retrain":
            print(json.dumps(retrain_svc.run_retrain(
                config, Store(config.store_path), args.db, dry_run=args.dry_run,
                candidate_accuracy=args.candidate_accuracy,
                current_accuracy=args.current_accuracy), indent=2, default=str))
        else:
            registry = retrain_svc.ModelRegistry(
                retrain_svc._settings(config)["registry_dir"])
            print(json.dumps(registry.rollback() if args.command == "model-rollback"
                             else registry.data, indent=2, default=str))
        return
    app = App(config, args.db, args.adapter)
    if args.command == "bench":
        from ocientai.services.bench import run_bench
        print(json.dumps(run_bench(app, repeats=args.repeats,
                                   profile=not args.no_profile),
                         indent=2, default=str))
        return
    if args.command == "backup":
        print(json.dumps(app.store.backup(args.out), indent=2))
        return
    if args.command == "restore":
        print(json.dumps(app.store.restore(args.source), indent=2))
        return
    if args.command == "schedule":
        from ocientai.services.automation import build_scheduler
        scheduler = build_scheduler(app)
        if args.run_due:
            print(json.dumps(scheduler.run_due(), indent=2, default=str))
        else:
            print(json.dumps({name: expr for name, (expr, _fn)
                              in scheduler.jobs.items()}, indent=2))
        return
    if args.command == "mcp":
        from ocientai.mcp_server import serve_stdio
        serve_stdio(app)
        return
    if args.command == "watch-anomalies":
        from ocientai.services.watcher import check_anomalies
        print(json.dumps(check_anomalies(app.adapter, app.store, config,
                                         update_baseline=args.update_baseline),
                         indent=2, default=str))
        return
    if args.command == "canary":
        from ocientai.services import future as future_svc
        out = future_svc.canary_resolve(config, args.session)
        if args.rollback:
            out["rollback"] = "set [future] canary_percent = 0 in config/app.toml (instant)"
        print(json.dumps(out, indent=2, default=str))
        return
    if args.command == "digest":
        from ocientai.services.audit import report_digest
        print(report_digest(app.store, config)["digest_markdown"])
    elif args.command == "saved-questions":
        print(json.dumps(app.store.saved_questions(), indent=2, default=str))
    elif args.command == "osi-export":
        from ocientai.services.audit import export_osi_yaml
        print(export_osi_yaml(app.store.load_catalog(), app.store.load_glossary(),
                              app.store.load_metrics()))
    elif args.command == "hard-examples":
        from ocientai.services.audit import mine_hard_examples
        print(json.dumps(mine_hard_examples(app.store), indent=2, default=str))
    elif args.command == "mine-history":
        print(json.dumps(app.mine_history(), indent=2, default=str))
    elif args.command == "history-queue":
        print(json.dumps(app.store.history_candidates(), indent=2, default=str))
    elif args.command in ("history-approve", "history-reject"):
        print(json.dumps(app.store.decide_history_candidate(
            args.candidate_id, approve=args.command == "history-approve"),
            indent=2, default=str))
    elif args.command == "refresh":
        print(json.dumps(app.refresh(args.scope, args.table, args.column),
                         indent=2, default=str))
    elif args.command in ("run-all", "run"):
        print(json.dumps(app.run("all" if args.command == "run-all" else args.kind), indent=2))
    elif args.command == "ask":
        print(json.dumps(app.engine.ask(args.question), indent=2, default=str))
    elif args.command in ("export-sft", "export-dpo"):
        from ocientai.services import finetune
        if args.command == "export-sft":
            out = args.out or "data/sft.jsonl"
            count = finetune.export_sft_dataset(app.store, out)
        else:
            out = args.out or "data/dpo.jsonl"
            count = finetune.export_dpo_dataset(app.store, out)
        print(json.dumps({"dataset": out, "rows": count,
                          **finetune.dataset_stats(out)}, indent=2))
    elif args.command == "eval":
        from ocientai.services.eval import grow_golden, run_eval
        print(json.dumps(run_eval(app, grow_golden(app.store)), indent=2, default=str))
    elif args.command == "drift":
        from ocientai.services.drift import check_drift
        print(json.dumps(check_drift(app.adapter, app.store, config),
                         indent=2, default=str))
    elif args.command == "question-analytics":
        print(json.dumps(app.store.question_analytics(), indent=2, default=str))
    elif args.command == "eval-report":
        from ocientai.services.eval import regression_report
        print(json.dumps(regression_report(app.store), indent=2, default=str))


if __name__ == "__main__":
    main()
