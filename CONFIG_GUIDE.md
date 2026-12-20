# OcientAI configuration guide — what lives outside code

Principle: **code is the engine, config is the rules, the catalog/glossary
is the business vocabulary.** Changing wording, synonyms, prompts,
precedence, thresholds, seeds or UI text should not need a code change.
Business-specific words (tables, columns, distinct values, glossary
synonyms, metrics, few-shot examples) are learned per tenant from the
connected database at Run All and stored in that tenant's store file —
they are never hardcoded and never shared across tenants.

## Audit: everything movable, and where it now lives

| Area | File to edit | What to edit | How training/feedback updates it | Reload | Per-tenant override | Validation on load |
|---|---|---|---|---|---|---|
| Understanding vocabulary, synonyms/operators, precedence, thresholds | `config/understanding.toml` | `[vocabulary]`, `[vocabulary.agg]`, `[precedence]`, `[thresholds]` | Corrections/feedback learn tenant glossary synonyms in the store; curated wording changes are edited here | Hot (mtime) | `config/tenants/<id>.understanding.toml`, deep-merged; `[vocabulary.extra]` appends | TOML parse; loader cache keyed by mtime |
| Generated vocabulary/operator bank (500+) | `config/understanding.toml` `[vocabulary.variants]` | Regenerate: `python3 tools/generate_config_banks.py` | New customer phrasings added to generator templates, regenerated, eval-checked | Hot | Tenant file replaces/appends | Dedup + count check in tests |
| LLM prompts + prompt example bank (500+) | `config/prompts.toml` | `[llm] system_prompt`, `[[examples]]` | Approved Q→SQL pairs become few-shots in tenant store; example bank is curated/generated, retrieved top-k, never injected wholesale | Hot | `config/tenants/<id>.prompts.toml` | TOML + template-field check |
| Scope rules (greeting/out-of-scope/vague/data words) | `config/scope.toml` | regexes, `[[out_of_scope]]`, `data_words`, universal guard `[[route]]` + conversation/logical/temporal/context/ambiguity/multilingual/security/execution/routing/outcomes/fallback/observability | False redirects reviewed from question log; add pattern here | Hot | `config/tenants/<id>.scope.toml` | Regexes compile-checked |
| Intent keywords | `config/intent.toml` | `[[patterns]]` order = precedence (incl. forecast/anomaly/report/troubleshoot/data-quality/followup/correction); `[[phrase_examples]]` bank 800+ | Misrouted questions from log become examples | Hot | `config/tenants/<id>.intent.toml` | Regex + intent enum check in router |
| Synonyms + Tanglish/Tamil (500+) | `config/synonyms.toml` | `[transliteration]`, `[glossary_synonyms]` | Tenant glossary synonyms learned from corrections (store); language variants regenerated/curated here | Hot | `config/tenants/<id>.synonyms.toml` | Dedup/count tests |
| Chart rules + behaviour cases (500+) | `config/chart.toml` | `[recommender]`, `[[cases]]` | Chart feedback → new cases | Hot | `config/tenants/<id>.chart.toml` | TOML; cases sampled in tests |
| Narrator templates/thresholds | `config/narrator.toml` | `[templates]`, `[thresholds]`, `[bank]` 765 variants/13 categories (tools/generate_narrator_intent_banks.py) | Wording edits here; numbers always from rows | Hot | `config/tenants/<id>.narrator.toml` | Template fields checked |
| Metric/glossary/few-shot seeds (500+ patterns) | `config/seeds.toml` | `[[metrics]]`, `[[metric_patterns]]`, `[few_shot] question_templates` | Applied on next Run All/Glossary; seeds execution-verified; approved/history examples in store win | Next Run All | `config/tenants/<id>.seeds.toml` | TOML; seed SQL execution-checked |
| UI text | `config/ui.toml` via `/api/ui-config` | `[text]` | Edit + refresh browser | Hot (API) | `config/tenants/<id>.ui.toml` | TOML |
| Suggestion chips | generated, not config | — | Per tenant from catalog/metrics/examples (`services/suggestions.py`) | Live | Automatic per tenant | — |
| Guardrail thresholds | `config/app.toml` `[guards]`, `[scope]`, `[ai]` | huge-table rows, key filter, confidence, roles | Tune from audit/question log | Restart (app config) | Budgets per tenant in registry | Typed config loader |
| Model/routing/escalation | `config/app.toml` `[llm]`, `[ai] escalation_model`, env `OA_LLM_*` | provider/model/base_url | Eval gate before promotion; rollback in model registry | Restart / env | Per-deployment | Provider allow-list |
| Cache/budgets/rate limits | `config/app.toml` `[ai]`, `[scale]`, `[tenants]` + tenant registry budgets | TTL, backend, per-tenant budgets | Usage records per tenant | Restart; budgets live in registry | Registry per tenant | Typed config |
| Automation schedules | `config/app.toml` `[automation]` | cron expressions, webhook | Edit + restart scheduler | Restart | Per-deployment | Scheduler parse |
| Eval golden sets (incl. 500 ambiguous) | `eval/questions_*.jsonl` | question + gold_sql/expect | Every real failure becomes a regression case; regenerate ambiguous set with `tools/generate_config_banks.py` | Next selftest | Per-business golden in tenant store (accuracy gate) | Gold SQL executed in tests |
| Training data | `training/data/*.jsonl` | SFT/DPO examples | Synthetic generator + approved/history pairs; eval gate + rollback | Next retrain | Per-tenant approved pairs in store | Execution-filtered |

## Reload behaviour

- **Hot reload (next question):** tuning (thresholds/limits/cues, see CONFIG_AUDIT.md), understanding, prompts, scope, intent,
  synonyms, chart, narrator, UI — loaders cache by file mtime.
- **Next Run All:** seeds (metrics/glossary/few-shot templates).
- **Restart:** `config/app.toml` (model, DB adapter, server, automation,
  cache backend) and env overrides (`OA_LLM_*`, `OA_API_KEY`, …).
- **Never in config:** secrets (use env/Secure Vault), tenant data,
  catalog/glossary/examples learned from a database (tenant store).

## Per-tenant override

Create `config/tenants/<tenant_id>.<name>.toml` with only the sections
to change. It deep-merges over `config/<name>.toml` (tables merge,
lists replace, `[vocabulary.extra]` lists append). Other tenants are
unaffected. Example: `config/tenants/acme.understanding.toml` with
`[thresholds] sample_limit = 3`.

## Validation

`services/rules_config.load_rules` validates on every (re)load: TOML
must parse, `*_regex`/`*_pattern` values must compile, `*_template`
placeholders must be simple `{field}` names. Invalid config raises
`ConfigError` naming file/section instead of silently misbehaving.
Bank counts/dedup and load-time are asserted in
`tests/unit/test_config_banks.py`; behaviour is asserted by the eval
sets in selftest.
