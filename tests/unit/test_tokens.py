import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oa_helpers import make_config, run_tests
from ocientai.services.tokens import DEFAULT_BUDGETS, TokenBudget, Tokenizer


def test_tokenizer_approx_counts():
    tok = Tokenizer("approx")
    assert tok.backend == "approx"
    assert tok.count("") == 0
    assert tok.count("hello") >= 1
    assert tok.count("hello world " * 100) > tok.count("hello world")
    # unknown backend names still work via approximation
    assert Tokenizer("whatever").count("hello world") >= 1


def test_tokenizer_optional_backends_fall_back():
    # tiktoken/transformers are optional; missing -> approx, never a crash.
    # (If installed in some env, backend may stay; counting must still work.)
    for backend in ("tiktoken", "transformers"):
        tok = Tokenizer(backend, model="nonexistent-model-xyz")
        assert tok.count("hello world") >= 1


def test_tokenizer_truncate_lines_then_hard_cut():
    tok = Tokenizer()
    text = "\n".join(f"line {i} with some words here" for i in range(50))
    assert tok.truncate(text, 100000) == text
    assert tok.truncate(text, 0) == ""
    assert tok.truncate(text, -5) == ""
    cut = tok.truncate(text, 20)
    assert tok.count(cut) <= 20 and len(cut) < len(text)
    one_line = "word " * 500
    cut = tok.truncate(one_line, 10)
    assert tok.count(cut) <= 10


def _budget(**ai):
    cfg = make_config()
    object.__setattr__(cfg, "ai", {**(cfg.ai or {}), **ai})
    return TokenBudget(cfg)


def test_token_budget_usable_window():
    budget = _budget(context_window=8192, reserved_output_tokens=1024)
    assert budget.usable_input == 7168
    tiny = _budget(context_window=100, reserved_output_tokens=1000)
    assert tiny.usable_input == 256  # floor, never negative


def test_assemble_orders_sections_and_reports_usage():
    budget = _budget(context_window=8192, reserved_output_tokens=1024)
    prompt, report = budget.assemble({
        "question": "QUESTION: how many customers?",
        "schema": "TABLE customers (customer_id INTEGER)",
        "system": "You are OcientAI.",
        "examples": "EXAMPLE Q: x\nEXAMPLE SQL: SELECT 1",
        "glossary": "",  # empty sections dropped
    })
    assert prompt.index("You are") < prompt.index("TABLE customers")
    assert prompt.index("TABLE customers") < prompt.index("QUESTION:")
    assert report["within_budget"] is True
    assert report["input_tokens"] == sum(report["sections"].values())
    assert "glossary" not in report["sections"]
    assert report["truncated"] == []


def test_assemble_truncates_examples_before_question():
    budget = _budget(context_window=512, reserved_output_tokens=256)
    big_examples = "\n".join(f"EXAMPLE {i}: " + "word " * 20 for i in range(100))
    prompt, report = budget.assemble({
        "system": "sys",
        "schema": "TABLE orders (order_id INTEGER, status TEXT)",
        "examples": big_examples,
        "question": "QUESTION: revenue by status?",
    })
    assert "QUESTION: revenue by status?" in prompt  # never dropped
    assert "examples" in report["truncated"]
    assert report["input_tokens"] <= report["usable_input"] or \
        "question" in report["sections"]


def test_custom_budgets_merge_with_defaults():
    budget = _budget(token_budgets={"schema": 0.9})
    assert budget.budgets["schema"] == 0.9
    assert budget.budgets["examples"] == DEFAULT_BUDGETS["examples"]


if __name__ == "__main__":
    run_tests(globals())
