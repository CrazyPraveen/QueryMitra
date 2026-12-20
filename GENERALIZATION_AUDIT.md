# Generalization Audit — every file

229 files inventoried (tracked + new in this change). Runtime src+config+UI must derive entity/measure/filter/join from the connected catalog; only domain-neutral language cues (total/average/by/not/top, revenue/sales as sum-language synonyms gated on catalog presence) remain. Tests/eval question fixtures/training JSONL are sample-schema regression data by design and labelled as such; the Pages demo sample DB is labelled mock/sample. Eval generators (gen_catalog_combinatorial, run_domains) derive cases from each catalog alone.

Business-noun hits below are post-fix grep counts (customer|orders|revenue|chennai|product); remaining runtime hits are comments, catalog-gated synonyms, or sum-language words — not table/column logic.

| file | class | business-noun hits (post-fix) |
|---|---|---|
| .github/workflows/ci.yml | other | 0 |
| .gitignore | other | 0 |
| API.md | docs (examples only) | 0 |
| AUDIT.md | docs (examples only) | 3 |
| CHANGELOG.md | docs (examples only) | 24 |
| CONFIG_GUIDE.md | docs (examples only) | 1 |
| DEPLOY.md | docs (examples only) | 2 |
| Dockerfile | other | 0 |
| ENHANCEMENTS.md | docs (examples only) | 2 |
| FIRST_CONNECT.md | docs (examples only) | 2 |
| FUTURE.md | docs (examples only) | 4 |
| GENERALIZATION_AUDIT.md | docs (examples only) | 0 |
| IDEA.md | docs (examples only) | 0 |
| IMPROVEMENTS.md | docs (examples only) | 0 |
| LICENSE | other | 0 |
| MANIFEST.in | other | 0 |
| MODEL_PLAN.md | docs (examples only) | 4 |
| Makefile | other | 1 |
| PLAN.md | docs (examples only) | 0 |
| README.md | docs (examples only) | 6 |
| ROLLOUT_READINESS.md | docs (examples only) | 10 |
| SCENARIO_MATRIX.md | docs (examples only) | 6 |
| TESTING.md | docs (examples only) | 0 |
| config/app.toml | config (domain-neutral / catalog-gated) | 0 |
| config/chart.toml | config (domain-neutral / catalog-gated) | 0 |
| config/intent.toml | config (domain-neutral / catalog-gated) | 2 |
| config/narrator.toml | config (domain-neutral / catalog-gated) | 0 |
| config/prompts.toml | config (domain-neutral / catalog-gated) | 0 |
| config/scope.toml | config (domain-neutral / catalog-gated) | 0 |
| config/seeds.toml | config (domain-neutral / catalog-gated) | 9 |
| config/synonyms.toml | config (domain-neutral / catalog-gated) | 2 |
| config/tenants/README.md | docs (examples only) | 0 |
| config/ui.toml | config (domain-neutral / catalog-gated) | 0 |
| config/understanding.toml | config (domain-neutral / catalog-gated) | 3 |
| deploy/Procfile | other | 0 |
| deploy/cloudflare-tunnel.md | docs (examples only) | 0 |
| deploy/huggingface/Dockerfile | other | 0 |
| deploy/huggingface/README.md | docs (examples only) | 0 |
| deploy/huggingface/entrypoint.sh | other | 0 |
| deploy/railway.json | other | 0 |
| deploy/render.yaml | other | 0 |
| docs/index.html | UI (labelled sample demo; live UI catalog-derived) | 96 |
| eval/bigdata_1m.py | eval fixture (sample-specific by design) | 44 |
| eval/gen_catalog_combinatorial.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/gen_questions_composed.py | eval generator/runner (catalog-derived; sample runners labelled) | 91 |
| eval/gen_questions_multiturn.py | eval generator/runner (catalog-derived; sample runners labelled) | 198 |
| eval/gen_questions_scenarios.py | eval generator/runner (catalog-derived; sample runners labelled) | 115 |
| eval/gen_questions_understanding.py | eval generator/runner (catalog-derived; sample runners labelled) | 138 |
| eval/questions_100.jsonl | eval fixture (sample-specific by design) | 239 |
| eval/questions_ambiguous.jsonl | eval fixture (sample-specific by design) | 1160 |
| eval/questions_composed.jsonl | eval fixture (sample-specific by design) | 255 |
| eval/questions_histogram.jsonl | eval fixture (sample-specific by design) | 21 |
| eval/questions_joins_big.jsonl | eval fixture (sample-specific by design) | 273 |
| eval/questions_multiturn.jsonl | eval fixture (sample-specific by design) | 379 |
| eval/questions_scenarios.jsonl | eval fixture (sample-specific by design) | 2248 |
| eval/questions_understanding.jsonl | eval fixture (sample-specific by design) | 215 |
| eval/run_catalog_combinatorial.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_domains.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_newdb.py | eval generator/runner (catalog-derived; sample runners labelled) | 3 |
| eval/run_questions_100.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_ambiguous.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_composed.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_joins_big.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_multiturn.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_scenarios.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| eval/run_questions_understanding.py | eval generator/runner (catalog-derived; sample runners labelled) | 0 |
| index.html | UI (labelled sample demo; live UI catalog-derived) | 96 |
| pyproject.toml | other | 0 |
| scripts/coverage_stdlib.py | other | 0 |
| src/ocientai/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/embeddings.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/factory.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/federation.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/generic_dbapi.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/http_llm.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/llm_common.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/mock_llm.py | runtime src (catalog-derived) | 47 |
| src/ocientai/adapters/mongo_db.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/pool.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/sqlite_db.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/vector_store.py | runtime src (catalog-derived) | 0 |
| src/ocientai/adapters/voice.py | runtime src (catalog-derived) | 0 |
| src/ocientai/api/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/api/fastapi_app.py | runtime src (catalog-derived) | 0 |
| src/ocientai/api/server.py | runtime src (catalog-derived) | 3 |
| src/ocientai/cli.py | runtime src (catalog-derived) | 0 |
| src/ocientai/config.py | runtime src (catalog-derived) | 0 |
| src/ocientai/core/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/core/errors.py | runtime src (catalog-derived) | 0 |
| src/ocientai/core/logging_setup.py | runtime src (catalog-derived) | 0 |
| src/ocientai/core/util.py | runtime src (catalog-derived) | 0 |
| src/ocientai/domain/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/domain/catalog.py | runtime src (catalog-derived) | 1 |
| src/ocientai/domain/models.py | runtime src (catalog-derived) | 0 |
| src/ocientai/mcp_server.py | runtime src (catalog-derived) | 0 |
| src/ocientai/ports/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/ports/database.py | runtime src (catalog-derived) | 0 |
| src/ocientai/ports/llm.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/__init__.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/accuracy.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/aggcache.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/audit.py | runtime src (catalog-derived) | 2 |
| src/ocientai/services/automation.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/bench.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/chat.py | runtime src (catalog-derived) | 2 |
| src/ocientai/services/critic.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/distcache.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/drift.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/entity_link.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/eval.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/export.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/finetune.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/future.py | runtime src (catalog-derived) | 6 |
| src/ocientai/services/guardrails.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/history_mining.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/insights.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/loadtest.py | runtime src (catalog-derived) | 1 |
| src/ocientai/services/metrics.py | runtime src (catalog-derived) | 8 |
| src/ocientai/services/onboarding.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/pipeline.py | runtime src (catalog-derived) | 10 |
| src/ocientai/services/planner.py | runtime src (catalog-derived) | 3 |
| src/ocientai/services/preflight.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/retrain.py | runtime src (catalog-derived) | 1 |
| src/ocientai/services/retrieval.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/router.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/rules_config.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/sample.py | runtime src (catalog-derived) | 37 |
| src/ocientai/services/scope.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/security.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/selftest.py | runtime src (catalog-derived) | 1 |
| src/ocientai/services/sketches.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/store.py | runtime src (catalog-derived) | 2 |
| src/ocientai/services/suggestions.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/synthdata.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/tenants.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/tokens.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/understanding.py | runtime src (catalog-derived) | 113 |
| src/ocientai/services/understanding_config.py | runtime src (catalog-derived) | 0 |
| src/ocientai/services/watcher.py | runtime src (catalog-derived) | 1 |
| src/ocientai/static/index.html | UI (labelled sample demo; live UI catalog-derived) | 22 |
| tests/_oa_helpers.py | test fixture (sample-specific by design) | 18 |
| tests/integration/test_api_auth_rate_limit.py | test fixture (sample-specific by design) | 0 |
| tests/integration/test_api_http.py | test fixture (sample-specific by design) | 21 |
| tests/integration/test_cli.py | test fixture (sample-specific by design) | 6 |
| tests/integration/test_cors_backend_ui.py | test fixture (sample-specific by design) | 1 |
| tests/integration/test_end_to_end_chat.py | test fixture (sample-specific by design) | 15 |
| tests/integration/test_frontend_static.py | test fixture (sample-specific by design) | 0 |
| tests/integration/test_mcp_stdio.py | test fixture (sample-specific by design) | 3 |
| tests/test_adapters.py | test fixture (sample-specific by design) | 26 |
| tests/test_audit.py | test fixture (sample-specific by design) | 30 |
| tests/test_core.py | test fixture (sample-specific by design) | 33 |
| tests/test_core_refactor.py | test fixture (sample-specific by design) | 0 |
| tests/test_embeddings.py | test fixture (sample-specific by design) | 26 |
| tests/test_enhancements.py | test fixture (sample-specific by design) | 41 |
| tests/test_finetune.py | test fixture (sample-specific by design) | 6 |
| tests/test_future.py | test fixture (sample-specific by design) | 25 |
| tests/test_future_api.py | test fixture (sample-specific by design) | 6 |
| tests/test_granular_refresh.py | test fixture (sample-specific by design) | 23 |
| tests/test_hardening.py | test fixture (sample-specific by design) | 0 |
| tests/test_history_mining.py | test fixture (sample-specific by design) | 22 |
| tests/test_improvements.py | test fixture (sample-specific by design) | 15 |
| tests/test_new_adapters.py | test fixture (sample-specific by design) | 49 |
| tests/test_retrain.py | test fixture (sample-specific by design) | 3 |
| tests/test_scope_guards.py | test fixture (sample-specific by design) | 30 |
| tests/test_skeleton.py | test fixture (sample-specific by design) | 4 |
| tests/test_synthdata.py | test fixture (sample-specific by design) | 6 |
| tests/unit/test_adapter_contract.py | test fixture (sample-specific by design) | 2 |
| tests/unit/test_adapters_factory_vector_voice.py | test fixture (sample-specific by design) | 14 |
| tests/unit/test_adapters_generic_dbapi.py | test fixture (sample-specific by design) | 68 |
| tests/unit/test_adapters_mongo.py | test fixture (sample-specific by design) | 25 |
| tests/unit/test_adapters_sqlite.py | test fixture (sample-specific by design) | 3 |
| tests/unit/test_audit_layers.py | test fixture (sample-specific by design) | 41 |
| tests/unit/test_catalog_combinatorial.py | test fixture (sample-specific by design) | 8 |
| tests/unit/test_chat_engine.py | test fixture (sample-specific by design) | 28 |
| tests/unit/test_cli_main.py | test fixture (sample-specific by design) | 5 |
| tests/unit/test_config.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_config_banks.py | test fixture (sample-specific by design) | 7 |
| tests/unit/test_core_errors_logging_util.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_critic_privacy.py | test fixture (sample-specific by design) | 34 |
| tests/unit/test_domain_models_catalog.py | test fixture (sample-specific by design) | 11 |
| tests/unit/test_drift_watcher.py | test fixture (sample-specific by design) | 23 |
| tests/unit/test_entity_link.py | test fixture (sample-specific by design) | 18 |
| tests/unit/test_finetune_eval.py | test fixture (sample-specific by design) | 13 |
| tests/unit/test_frontend_ask_wiring.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_future_layers.py | test fixture (sample-specific by design) | 27 |
| tests/unit/test_fuzz_properties.py | test fixture (sample-specific by design) | 30 |
| tests/unit/test_glossary_metrics.py | test fixture (sample-specific by design) | 45 |
| tests/unit/test_guardrails.py | test fixture (sample-specific by design) | 23 |
| tests/unit/test_history_mining.py | test fixture (sample-specific by design) | 34 |
| tests/unit/test_insights_narrator.py | test fixture (sample-specific by design) | 9 |
| tests/unit/test_live_browser_bugs.py | test fixture (sample-specific by design) | 19 |
| tests/unit/test_llm_adapters.py | test fixture (sample-specific by design) | 15 |
| tests/unit/test_metadata_edit_ui.py | test fixture (sample-specific by design) | 4 |
| tests/unit/test_mock_complex_general.py | test fixture (sample-specific by design) | 18 |
| tests/unit/test_mock_demo_fixes.py | test fixture (sample-specific by design) | 23 |
| tests/unit/test_narrator_intent_banks.py | test fixture (sample-specific by design) | 3 |
| tests/unit/test_packaging_static.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_pipeline.py | test fixture (sample-specific by design) | 39 |
| tests/unit/test_planner_router.py | test fixture (sample-specific by design) | 18 |
| tests/unit/test_ports_optional_api.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_preflight_suggestions.py | test fixture (sample-specific by design) | 2 |
| tests/unit/test_questions_100.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_questions_histogram.py | test fixture (sample-specific by design) | 3 |
| tests/unit/test_questions_joins_big.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_questions_multiturn.py | test fixture (sample-specific by design) | 3 |
| tests/unit/test_retrain_registry_gate.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_retrieval.py | test fixture (sample-specific by design) | 65 |
| tests/unit/test_scenarios_newdb.py | test fixture (sample-specific by design) | 9 |
| tests/unit/test_scope.py | test fixture (sample-specific by design) | 18 |
| tests/unit/test_scope_universal.py | test fixture (sample-specific by design) | 9 |
| tests/unit/test_security_privacy.py | test fixture (sample-specific by design) | 0 |
| tests/unit/test_sketches_cache.py | test fixture (sample-specific by design) | 2 |
| tests/unit/test_store_crud.py | test fixture (sample-specific by design) | 37 |
| tests/unit/test_synthdata.py | test fixture (sample-specific by design) | 28 |
| tests/unit/test_tenants_rollout.py | test fixture (sample-specific by design) | 11 |
| tests/unit/test_tokens.py | test fixture (sample-specific by design) | 9 |
| tests/unit/test_understanding.py | test fixture (sample-specific by design) | 7 |
| tests/unit/test_vocabulary_bank.py | test fixture (sample-specific by design) | 0 |
| tools/generate_api_docs.py | generator tool (domain-neutral templates) | 0 |
| tools/generate_config_banks.py | generator tool (domain-neutral templates) | 1 |
| tools/generate_narrator_intent_banks.py | generator tool (domain-neutral templates) | 2 |
| tools/generate_vocabulary_bank.py | generator tool (domain-neutral templates) | 1 |
| training/README.md | training data (sample-derived; generator catalog-derived) | 0 |
| training/data/synth_dpo.jsonl | training data (sample-derived; generator catalog-derived) | 5511 |
| training/data/synth_stats.json | training data (sample-derived; generator catalog-derived) | 0 |
| training/data/synth_train.jsonl | training data (sample-derived; generator catalog-derived) | 23639 |
| training/data/synth_val.jsonl | training data (sample-derived; generator catalog-derived) | 2681 |
| training/train_qlora.py | training data (sample-derived; generator catalog-derived) | 0 |
