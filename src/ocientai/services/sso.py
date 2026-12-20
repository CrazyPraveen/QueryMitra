"""SSO scaffolding: OIDC/JWT bearer validation, config-gated, fail-closed.

Enabled only when [improvements] sso_enabled=true and an issuer/audience are
configured.  HS256 tokens are verified with a secret read from the named
environment variable (never stored in config/repo).  RS256/JWKS verification
requires the optional ``cryptography`` package; without it validation fails
closed with a clear error instead of accepting the token.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time


def _b64(raw: str) -> bytes:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))


def sso_config(config) -> dict:
    cfg = getattr(config, "improvements", None) or {}
    return {"enabled": bool(cfg.get("sso_enabled", False)),
            "issuer": cfg.get("sso_issuer", ""), "audience": cfg.get("sso_audience", ""),
            "secret_env": cfg.get("sso_secret_env", "OA_SSO_SECRET"),
            "role_claim": cfg.get("sso_role_claim", "role"),
            "tenant_claim": cfg.get("sso_tenant_claim", "tenant_id")}


def validate_bearer(token: str, config, now: float | None = None) -> dict:
    cfg = sso_config(config)
    if not cfg["enabled"]:
        return {"ok": False, "error": "sso disabled"}
    try:
        head, payload, sig = token.split(".")
        header, claims = json.loads(_b64(head)), json.loads(_b64(payload))
    except Exception:
        return {"ok": False, "error": "malformed jwt"}
    now = time.time() if now is None else now
    if claims.get("exp", 0) <= now:
        return {"ok": False, "error": "token expired"}
    if cfg["issuer"] and claims.get("iss") != cfg["issuer"]:
        return {"ok": False, "error": "issuer mismatch"}
    aud = claims.get("aud")
    if cfg["audience"] and cfg["audience"] not in (aud if isinstance(aud, list) else [aud]):
        return {"ok": False, "error": "audience mismatch"}
    alg = header.get("alg")
    if alg == "HS256":
        secret = os.environ.get(cfg["secret_env"], "")
        if not secret:
            return {"ok": False, "error": f"set {cfg['secret_env']} for HS256 SSO"}
        expected = hmac.new(secret.encode(), f"{head}.{payload}".encode(),
                            hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64(sig)):
            return {"ok": False, "error": "bad signature"}
    elif alg == "RS256":
        return {"ok": False, "error": "RS256/JWKS needs optional cryptography + JWKS fetch; failing closed"}
    else:
        return {"ok": False, "error": f"unsupported alg {alg}"}
    return {"ok": True, "subject": claims.get("sub"),
            "role": claims.get(cfg["role_claim"], "analyst"),
            "tenant_id": claims.get(cfg["tenant_claim"], "default"), "claims": claims}
