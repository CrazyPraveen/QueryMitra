"""Layer 10: small-model-first routing/escalation + semantic cache keys."""
import hashlib
import re


def cache_key(question: str, adapter_name: str, role: str,
              catalog_version: int = 0) -> str:
    """Semantic-cache key; catalog version makes refresh/drift invalidate."""
    normalised = re.sub(r"\s+", " ", question.strip().lower())
    return hashlib.sha256(
        f"{adapter_name}|{role}|v{catalog_version}|{normalised}".encode()).hexdigest()


def should_escalate(confidence: float, critic_ok: bool, config) -> bool:
    """Escalate to the bigger configured model only when needed."""
    if not config.ai_flag("escalation_model", ""):
        return False
    threshold = float(config.ai_flag("confidence_threshold", 0.55))
    return (not critic_ok) or confidence < threshold


def make_escalation_llm(config):
    """Build the escalation provider from config (same provider, bigger model)."""
    model = config.ai_flag("escalation_model", "")
    if not model or config.llm.provider == "mock":
        return None
    from dataclasses import replace

    from querymitra.adapters.http_llm import make_llm_provider
    return make_llm_provider(replace(config.llm, model=model))
