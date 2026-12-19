"""Loader for config/understanding.toml — vocabulary, precedence rules,
synonyms/operators and thresholds for the question-understanding engine.

Separation of concerns (Praveen's ask): the ENGINE is code
(services/understanding.py); the RULES are config. Defaults ship in
``config/understanding.toml``. A tenant overrides them with
``config/tenants/<tenant_id>.understanding.toml`` (deep-merged over the
base; ``[vocabulary.extra]`` lists append instead of replacing), or
programmatically via an overrides dict. ``OA_UNDERSTANDING_CONFIG``
points at an alternate base file.

Business words (tables/columns/values/glossary synonyms) are never in
these files: they are learned per tenant from the connected catalog.
"""
import copy
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def _candidate_paths() -> list[Path]:
    paths = []
    env = os.environ.get("OA_UNDERSTANDING_CONFIG", "")
    if env:
        paths.append(Path(env))
    paths.append(Path.cwd() / "config" / "understanding.toml")
    # repo layout: src/ocientai/services/ -> repo root
    paths.append(Path(__file__).resolve().parents[3]
                 / "config" / "understanding.toml")
    return paths


def base_config_path() -> Path | None:
    for path in _candidate_paths():
        if path.is_file():
            return path
    return None


def tenant_config_path(tenant_id: str) -> Path | None:
    if not tenant_id or tenant_id == "default":
        return None
    base = base_config_path()
    roots = [Path.cwd() / "config" / "tenants"]
    if base is not None:
        roots.append(base.parent / "tenants")
    for root in roots:
        path = root / f"{tenant_id}.understanding.toml"
        if path.is_file():
            return path
    return None


def deep_merge(base: dict, override: dict) -> dict:
    """Dicts merge key-by-key; lists/scalars in override replace base,
    except vocabulary.extra lists which append to the matching list."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if key == "extra" and isinstance(value, dict):
            vocab = out  # extra lives inside [vocabulary]
            for list_key, additions in value.items():
                target = vocab.get(list_key)
                if isinstance(target, list) and isinstance(additions, list):
                    vocab[list_key] = target + [a for a in additions
                                                if a not in target]
                elif isinstance(additions, dict):
                    # e.g. extra.agg = {sum = ["turnover"]}
                    section = vocab.setdefault(list_key, {})
                    for sub_key, sub_add in additions.items():
                        existing = section.get(sub_key, [])
                        section[sub_key] = existing + [
                            a for a in sub_add if a not in existing]
                else:
                    vocab[list_key] = copy.deepcopy(additions)
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class UnderstandingConfig:
    raw: dict = field(default_factory=dict)
    source: str = ""

    # -- accessors ------------------------------------------------------
    def vocab(self, name: str) -> tuple:
        words = self.raw.get("vocabulary", {}).get(name, []) or []
        if not words:
            # universal vocabulary bank fallback (45 categories)
            words = self.raw.get("vocabulary_bank", {}).get(name, []) or []
        return tuple(words)

    def vocabulary_bank(self) -> dict:
        return {k: tuple(v) for k, v in
                (self.raw.get("vocabulary_bank", {}) or {}).items()}

    def agg(self) -> dict:
        return {k: tuple(v) for k, v in
                (self.raw.get("vocabulary", {}).get("agg", {}) or {}).items()}

    def granularity(self) -> dict:
        return {k: tuple(v) for k, v in
                (self.raw.get("vocabulary", {}).get("granularity", {})
                 or {}).items()}

    def mapping(self, name: str) -> dict:
        value = self.raw.get(name, {}) or {}
        return dict(value) if isinstance(value, dict) else {}

    def precedence(self, name: str, default=True):
        return self.raw.get("precedence", {}).get(name, default)

    def precedence_order(self) -> list:
        return list(self.raw.get("precedence", {}).get("order", []) or [])

    def threshold(self, name: str, default):
        return self.raw.get("thresholds", {}).get(name, default)


_cache: dict = {}


def load_understanding_config(tenant_id: str = "",
                              overrides: dict | None = None,
                              path: str | Path | None = None
                              ) -> UnderstandingConfig:
    """Base config + optional tenant file + optional dict overrides.
    Cached by (path, tenant, mtimes); overrides bypass the cache."""
    base_path = Path(path) if path else base_config_path()
    tenant_path = tenant_config_path(tenant_id) if tenant_id else None
    cache_key = (str(base_path), str(tenant_path),
                 base_path.stat().st_mtime if base_path else 0,
                 tenant_path.stat().st_mtime if tenant_path else 0)
    if overrides is None and cache_key in _cache:
        return _cache[cache_key]
    raw: dict = {}
    sources = []
    if base_path is not None and base_path.is_file():
        raw = tomllib.loads(base_path.read_text())
        sources.append(str(base_path))
    if tenant_path is not None:
        raw = deep_merge(raw, tomllib.loads(tenant_path.read_text()))
        sources.append(str(tenant_path))
    if overrides:
        raw = deep_merge(raw, overrides)
        sources.append("overrides")
    cfg = UnderstandingConfig(raw=raw, source=" + ".join(sources))
    if overrides is None:
        _cache[cache_key] = cfg
    return cfg
