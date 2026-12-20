"""Accessors for config/tuning.toml (thresholds/limits/cues/templates).

Hot-reloaded and per-tenant overridable via rules_config.load_rules;
values are type-validated against the in-code default so a bad edit
raises ConfigError instead of silently changing behaviour. The
default argument at each call site is the previous hardcoded value,
used only if the config file/section is absent.
"""
import time

from ocientai.core.errors import ConfigError
from ocientai.services.rules_config import load_rules

_cache: dict = {}
_CACHE_TTL = 1.0  # seconds; hot reload still applies within a second


def _raw(section: str, key: str, tenant_id: str = ""):
    now = time.monotonic()
    hit = _cache.get(tenant_id)
    if hit is None or now - hit[0] > _CACHE_TTL:
        hit = (now, load_rules("tuning", tenant_id))
        _cache[tenant_id] = hit
    return hit[1].get(section, {}).get(key)


def tune(section: str, key: str, default, tenant_id: str = ""):
    value = _raw(section, key, tenant_id)
    if value is None:
        return default
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"tuning.{section}.{key} must be a boolean")
        return value
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"tuning.{section}.{key} must be a number")
        return type(default)(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"tuning.{section}.{key} must be a string")
        return value
    return value


def tune_list(section: str, key: str, default, tenant_id: str = "") -> list:
    value = _raw(section, key, tenant_id)
    if value is None:
        return list(default)
    if not isinstance(value, list):
        raise ConfigError(f"tuning.{section}.{key} must be a list")
    return value


def tune_dict(section: str, key: str, default, tenant_id: str = "") -> dict:
    value = _raw(section, key, tenant_id)
    if value is None:
        return dict(default)
    if not isinstance(value, dict):
        raise ConfigError(f"tuning.{section}.{key} must be a table")
    return value
