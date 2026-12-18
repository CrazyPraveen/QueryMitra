# QueryMitra gap audit — loops, holes, missed-but-helpful

## AI model / generation
- [ ] Constrained decoding (grammar/JSON-schema enforced at token level)
- [ ] Self-consistency voting on by default for hard questions (cost-aware)
- [ ] Speculative decoding / draft model for latency
- [x] Prompt versioning + A/B with eval gate (canary exists; A/B stats pending)
- [ ] Temperature/top-p auto-tuning per intent
- [ ] Negative examples in prompt (what NOT to do) from critic rejections
- [ ] SQL dialect transpilation check (sqlglot round-trip per dialect)
- [ ] Result-shape verification (expected columns/types vs actual)

## Guardrails
- [x] Column-level allow/deny lists per role (beyond PII masking)
- [ ] Row-level security passthrough (user's own DB privileges enforced)
- [ ] Query cost budget per user/day with hard stop
- [x] Sensitive literal detection in questions (secrets pasted by users)
- [x] Output guardrail: numbers in narration must exist in result rows
- [ ] Rate limit per user + per DB, concurrency cap on heavy queries

## Glossary / semantic layer
- [ ] Glossary approval workflow + owners per term/metric
- [x] Synonym conflict detection (same word -> two metrics)
- [ ] Metric lineage: metric -> tables/columns -> dashboards using it
- [ ] Deprecated term handling with replacement suggestions
- [x] Glossary import/export (OSI YAML) for Ocient semantic models round-trip

## Metadata / profiling
- [x] Column cardinality + entropy for better schema linking
- [x] Value distribution histograms for numeric/date columns
- [x] Freshness SLA per table (last loaded, expected cadence)
- [x] Data quality scores (null spikes, duplicate keys, orphan FKs)
- [ ] Sample-row privacy review queue before storing samples

## Context window / retrieval
- [ ] Prompt compression (schema summarisation for 500+ table DBs)
- [x] Hierarchical retrieval: DB -> schema -> table -> column
- [ ] Long-conversation summarisation instead of truncation
- [x] Retrieval recall@k measurement in evals (is linking missing tables?)

## Fine-tuning / learning
- [x] Hard-example mining from critic rejections + user edits (edit = DPO pair)
- [ ] Curriculum: easy -> hard synthetic progression
- [ ] Catastrophic-forgetting check: general SQL eval after each retrain
- [ ] Adapter merging / model soup of per-DB adapters
- [ ] Teacher distillation from 14B/32B into 3B on verified answers
- [x] Training data decontamination vs eval golden set

## Product / ops (helpful even if unused today)
- [ ] Slack/Teams/WhatsApp channel adapters
- [x] Scheduled reports (daily metric digest to email/chat)
- [x] Saved questions + dashboards from chat answers
- [ ] Multi-tenancy (many customers, isolated catalogs/glossaries)
- [ ] SSO/SAML, SCIM provisioning
- [ ] Usage billing/metering per team
- [ ] Backup/restore of metadata store, disaster recovery runbook
- [ ] Plugin system for custom intents/tools

## Deferred (with reason)
- Constrained decoding / speculative decoding: needs model-server support
  (vLLM grammar / draft model); structured JSON + validation covers now.
- Self-consistency default / temperature auto-tuning: cost; config exists.
- Negative examples, dialect transpilation, result-shape verification:
  partial via critic/AST/output guardrail; full versions next iteration.
- Row-level security passthrough, per-user cost hard-stop, concurrency caps:
  need real multi-user deployment + DB grants to verify.
- Glossary owners/approval, metric lineage, deprecated terms: workflow UI work.
- Sample-row privacy review queue: PII samples already not stored by default.
- Prompt compression, long-conversation summarisation: token budget exists;
  needed at 500+ tables / long sessions.
- Curriculum, forgetting check, adapter merging, distillation: need GPU runs.
- Slack/Teams/WhatsApp, multi-tenancy, SSO/SCIM, billing, backup/DR runbook,
  plugin system: product/ops phase, needs external accounts/infra.
