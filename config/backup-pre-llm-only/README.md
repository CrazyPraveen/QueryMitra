# Config backup — pre LLM-only ablation

Verbatim copy of every `config/*.toml` (and `config/tenants/`) taken
before adding the `OA_LLM_ONLY=1` ablation mode. Nothing was deleted
or moved: the live files in `config/` are untouched and remain the
default. The ablation mode does not read these copies; it bypasses
the rule files at runtime instead of removing them.

Restore (only if a live config file is ever damaged):

```bash
cp config/backup-pre-llm-only/*.toml config/
```

Enable/disable the ablation itself is an env/config switch, not a
file move — see `LLM_ONLY_ABLATION.md` in the repo root.
