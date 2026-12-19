"""Generic loader for config/<name>.toml rule files.

Every movable rule set (prompts, scope, intent, synonyms/Tanglish,
chart, narrator, seeds, UI text, understanding) lives in config/*.toml,
not in code. Per-tenant override: config/tenants/<tenant>.<name>.toml
deep-merged over the base ([vocabulary.extra]-style append supported
via understanding_config.deep_merge). Hot reload: files are re-read
when their mtime changes, so edits apply to the next question without
restart. Validation on load: TOML must parse to tables, regex strings
must compile, template placeholders must be known — invalid config
raises ConfigError with the file/section, never silently misbehaves.
"""
import re
import string
import tomllib
from pathlib import Path

from ocientai.core.errors import ConfigError
from ocientai.services.understanding_config import deep_merge

_cache: dict = {}


def _roots() -> list[Path]:
    return [Path.cwd() / "config",
            Path(__file__).resolve().parents[3] / "config"]


def rules_path(name: str, tenant_id: str = "") -> Path | None:
    for root in _roots():
        if tenant_id and tenant_id != "default":
            path = root / "tenants" / f"{tenant_id}.{name}.toml"
            if path.is_file():
                return path
        path = root / f"{name}.toml"
        if path.is_file():
            return path
    return None


def _validate(name: str, raw: dict, source: str) -> None:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source}: top level must be a TOML table")

    def walk(node, trail):
        if isinstance(node, dict):
            for key, value in node.items():
                if key.endswith(("_regex", "_pattern")) and \
                        isinstance(value, str):
                    try:
                        re.compile(value)
                    except re.error as exc:
                        raise ConfigError(
                            f"{source}: invalid regex at {trail}.{key}: "
                            f"{exc}") from exc
                walk(value, f"{trail}.{key}" if trail else key)
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{trail}[{i}]")
        elif isinstance(node, str) and "{placeholder}" in node:
            raise ConfigError(f"{source}: unresolved placeholder at {trail}")

    walk(raw, name)
    # template placeholders must be simple {name} fields
    def templates(node, trail):
        if isinstance(node, dict):
            for k, v in node.items():
                templates(v, f"{trail}.{k}")
        elif isinstance(node, str) and "{" in node and \
                trail.rsplit(".", 1)[-1].endswith("_template"):
            for _lit, field, _spec, _conv in string.Formatter().parse(node):
                if field is not None and not re.fullmatch(
                        r"[a-z_][a-z0-9_]*", field):
                    raise ConfigError(
                        f"{source}: bad template field {{{field}}} at {trail}")
    templates(raw, name)


def load_rules(name: str, tenant_id: str = "",
               overrides: dict | None = None) -> dict:
    """Merged, validated rules dict for config/<name>.toml (+ tenant)."""
    base = rules_path(name)
    tenant = rules_path(name, tenant_id) if tenant_id else None
    if tenant == base:
        tenant = None
    key = (name, tenant_id,
           base.stat().st_mtime if base else 0,
           tenant.stat().st_mtime if tenant else 0)
    if overrides is None and key in _cache:
        return _cache[key]
    raw: dict = {}
    for path in (base, tenant):
        if path is not None and path.is_file():
            try:
                parsed = tomllib.loads(path.read_text())
            except tomllib.TOMLDecodeError as exc:
                raise ConfigError(f"{path}: invalid TOML: {exc}") from exc
            _validate(name, parsed, str(path))
            raw = deep_merge(raw, parsed)
    if overrides:
        _validate(name, overrides, "overrides")
        raw = deep_merge(raw, overrides)
    if overrides is None:
        _cache[key] = raw
    return raw
