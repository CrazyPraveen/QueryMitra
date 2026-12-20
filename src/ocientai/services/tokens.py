"""Layer 15: tokenizer + context-window / token-budget management.

Approximate tokenizer fallback (chars/4, word-aware) with optional real
tokenizer (tiktoken / transformers) when installed and configured.
Per-section budgets; over-budget prompts are truncated by priority:
question/system/metrics are never dropped, examples drop first, then
glossary, then schema lines (least-relevant last lines first).
"""
import math
import re

from ocientai.core.logging_setup import get_logger
from ocientai.services.tuning import tune, tune_list
log = get_logger("tokens")

DEFAULT_BUDGETS = {  # fraction of usable input window per section (config/tuning.toml [tokens])
    name: tune("tokens", f"budget_{name}", default)
    for name, default in (("system", 0.10), ("schema", 0.45),
                          ("glossary", 0.10), ("metrics", 0.05),
                          ("examples", 0.20), ("history", 0.05),
                          ("question", 0.05))}
DROP_ORDER = tune_list("tokens", "drop_order",
                       ["examples", "history", "glossary", "schema"])


class Tokenizer:
    def __init__(self, backend: str = "approx", model: str = ""):
        self.backend = backend
        self._enc = None
        if backend == "tiktoken":
            try:
                import tiktoken  # optional
                self._enc = tiktoken.get_encoding("cl100k_base")
            except Exception:
                self.backend = "approx"
        elif backend == "transformers" and model:
            try:
                from transformers import AutoTokenizer  # optional
                self._enc = AutoTokenizer.from_pretrained(model)
            except Exception:
                self.backend = "approx"

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            try:
                return len(self._enc.encode(text))
            except Exception as exc:
                log.debug("tokenizer encode failed, using approximation: %s", exc)
        # word-aware approximation: ~4 chars/token, punctuation counts extra
        words = len(re.findall(r"\S+", text))
        return max(1, math.ceil(max(len(text) / tune("tokens", "chars_per_token", 4), words * tune("tokens", "word_token_factor", 1.3))))

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        if self.count(text) <= max_tokens:
            return text
        # drop whole lines from the end (least relevant last), then hard-cut
        lines = text.split("\n")
        while lines and self.count("\n".join(lines)) > max_tokens:
            lines.pop()
        out = "\n".join(lines)
        while out and self.count(out) > max_tokens:
            out = out[:int(len(out) * 0.9)]
        return out


class TokenBudget:
    def __init__(self, config):
        ai = config.ai or {}
        self.context_window = int(ai.get("context_window", 8192))
        self.reserved_output = int(ai.get("reserved_output_tokens",
                                          config.llm.max_tokens))
        self.budgets = {**DEFAULT_BUDGETS, **(ai.get("token_budgets") or {})}
        self.tokenizer = Tokenizer(str(ai.get("tokenizer", "approx")),
                                   config.llm.model)

    @property
    def usable_input(self) -> int:
        return max(256, self.context_window - self.reserved_output)

    def assemble(self, sections: dict[str, str]) -> tuple[str, dict]:
        """Fit sections into the window; return (prompt, usage report)."""
        tok, usable = self.tokenizer, self.usable_input
        fitted, usage, truncated = {}, {}, []
        for name, text in sections.items():
            if not text:
                continue
            budget = int(usable * self.budgets.get(name, 0.10))
            if name in ("question", "system", "metrics"):
                budget = max(budget, tok.count(text))  # never drop these
            fitted[name] = tok.truncate(text, budget)
            if fitted[name] != text:
                truncated.append(name)
        total = sum(tok.count(t) for t in fitted.values())
        for name in DROP_ORDER:  # still over: shrink lowest priority first
            if total <= usable:
                break
            if name in fitted and fitted[name]:
                excess = total - usable
                fitted[name] = tok.truncate(
                    fitted[name], max(0, tok.count(fitted[name]) - excess))
                if name not in truncated:
                    truncated.append(name)
                total = sum(tok.count(t) for t in fitted.values())
        order = ["system", "schema", "glossary", "metrics", "examples",
                 "history", "question"]
        prompt = "\n\n".join(fitted[n] for n in order if fitted.get(n))
        usage = {n: tok.count(t) for n, t in fitted.items() if t}
        report = {"tokenizer": tok.backend, "context_window": self.context_window,
                  "reserved_output": self.reserved_output,
                  "usable_input": usable, "input_tokens": sum(usage.values()),
                  "sections": usage, "truncated": truncated,
                  "within_budget": sum(usage.values()) <= usable}
        return prompt, report
