#!/usr/bin/env python3
"""Generate 500+ narrator template variants + intent examples.

Categories: top, bottom, anomaly, trend, concentration, compare,
forecast, empty, stable, spread, growth, decline, followups, plus
Tamil/simple-English wording. Templates only phrase numbers computed
from rows; placeholders are validated against each category's fields.
Idempotent: replaces the marked bank section in config/narrator.toml
and config/intent.toml.
"""
import itertools
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# category -> (allowed placeholders, base templates)
BASE = {
    "top": ({"label", "value", "share_pct", "total"}, [
        "{label} leads with {value} ({share_pct}% of the total {total}).",
        "{label} is highest at {value}, {share_pct}% of {total}.",
        "Top is {label}: {value} out of {total} ({share_pct}%).",
        "{label} mukkiyam: {value} ({share_pct}% of total {total}).",
        "Simple: {label} has the most, {value}.",
    ]),
    "bottom": ({"label", "value", "share_pct", "total"}, [
        "{label} is lowest at {value} ({share_pct}% of {total}).",
        "Bottom is {label}: {value} out of {total}.",
        "{label} has the least, {value}.",
        "{label} romba kammi: {value}.",
    ]),
    "anomaly": ({"label", "value", "average"}, [
        "Anomaly: {label} = {value} is far from the average {average}.",
        "{label} stands out: {value} vs average {average}.",
        "Unusual: {label} at {value}, average is {average}.",
        "{label} vera maari irukku: {value}, average {average}.",
    ]),
    "trend": ({"direction", "later", "earlier"}, [
        "Trend is {direction}: later values average {later} vs {earlier} earlier.",
        "Overall {direction}: {earlier} earlier, {later} later.",
        "Direction: {direction} ({earlier} -> {later}).",
        "Pokku {direction}: munna {earlier}, ippo {later}.",
    ]),
    "concentration": ({"top_n", "pct"}, [
        "Concentrated: top {top_n} account for over {pct}% of the total.",
        "Top {top_n} hold more than {pct}% — concentrated.",
        "Most value sits in the top {top_n} (over {pct}%).",
    ]),
    "compare": ({"label", "value", "other_label", "other_value", "diff_pct"}, [
        "{label} ({value}) vs {other_label} ({other_value}): {diff_pct}% difference.",
        "{label} is {diff_pct}% away from {other_label}.",
        "Compare: {label} {value}, {other_label} {other_value}.",
    ]),
    "forecast": ({"value", "direction"}, [
        "If the trend continues, next period is roughly {value} ({direction}).",
        "Simple forecast: about {value} next, trend {direction}.",
        "Adutha period approx {value} ({direction}).",
    ]),
    "empty": (set(), [
        "No matching rows found.",
        "Nothing matched — try loosening the filters.",
        "Empty result: check value spellings and date range.",
        "Onnum kidaikala — filter konjam relax pannunga.",
        "Zero rows. The filters may exclude everything.",
    ]),
    "stable": ({"average"}, [
        "Stable: values stay close to the average {average}.",
        "No big swings; average is {average}.",
        "Steady around {average}.",
    ]),
    "spread": ({"min_value", "max_value", "range_value"}, [
        "Spread: from {min_value} to {max_value} (range {range_value}).",
        "Lowest {min_value}, highest {max_value}.",
        "Range is {range_value} ({min_value} to {max_value}).",
    ]),
    "growth": ({"pct"}, [
        "Growth of {pct}% from first to last.",
        "Up {pct}% overall.",
        "{pct}% increase first to last.",
    ]),
    "decline": ({"pct"}, [
        "Decline of {pct}% from first to last.",
        "Down {pct}% overall.",
        "{pct}% decrease first to last.",
    ]),
    "followup": ({"label", "column", "measure"}, [
        "Only {label}",
        "Break this down by {column}",
        "Show counts by {column}",
        "Chart {measure} by {column}",
        "Compare {column} with previous period",
        "Exclude {label} and show again",
        "Top 5 {column} by {measure}",
        "{label} mattum kaattu",
    ]),
}
OPENERS = ["", "Note: ", "Insight: ", "Summary: ", "Paarunga: "]
CLOSERS = ["", " Worth a look.", " Check the details below."]


def variants():
    out = {}
    for cat, (allowed, bases) in BASE.items():
        seen, rows = set(), []
        for base, opener, closer in itertools.product(
                bases, OPENERS, CLOSERS):
            text = opener + base + closer
            if text in seen:
                continue
            seen.add(text)
            fields = set(re.findall(r"\{(\w+)\}", text))
            assert fields <= allowed, (cat, text, fields - allowed)
            rows.append(text)
        out[cat] = rows
    return out


INTENT_EXAMPLES = {
    "forecast": ["forecast {measure} next month", "predict {measure}",
                 "what will {table} count be next quarter"],
    "anomaly": ["any anomalies in {measure}", "unusual {table}",
                "outliers by city"],
    "report": ["give me a report", "export this", "download summary"],
    "troubleshoot": ["why is the result empty", "wrong answer",
                     "no rows why"],
    "followup": ["only {value}", "now excluding {value}",
                 "what about segment"],
    "correction": ["not {value}, {other_value} instead", "sorry, by {dimension}"],
    "clarify": ["best", "summary", "details"],
    "metadata_question": ["what tables are there", "columns in {table}",
                          "describe the schema"],
    "data_quality": ["duplicate records", "null values in {table}",
                     "distinct values of city"],
    "compare": ["compare {value} vs {other_value}", "difference between {value} and {other_value}"],
    "chart": ["chart {measure} by {dimension}", "histogram of {table}"],
    "sql_only": ["give me sql for top {dimension}", "write a query for {measure}"],
}
PREFIXES = ["", "please ", "can you ", "show me ", "tell me ",
            "i want to know ", "could you "]


def main():
    bank = variants()
    total = sum(len(v) for v in bank.values())
    lines = ["", "# ---- generated narrator bank "
             "(tools/generate_narrator_intent_banks.py) ----",
             "[bank]"]
    for cat, rows in bank.items():
        lines.append(f"{cat} = {json.dumps(rows, ensure_ascii=False)}")
    path = ROOT / "config" / "narrator.toml"
    text = path.read_text()
    marker = "\n# ---- generated narrator bank"
    if marker in text:
        text = text[:text.index(marker)]
    path.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n")

    examples = []
    for intent, phrases in INTENT_EXAMPLES.items():
        for phrase, prefix in itertools.product(phrases, PREFIXES):
            examples.append((intent, prefix + phrase))
    lines = ["", "# ---- generated intent examples v2 "
             "(tools/generate_narrator_intent_banks.py) ----"]
    for intent, phrase in examples:
        lines += ["[[phrase_examples]]", f'intent = "{intent}"',
                  f"phrase = {json.dumps(phrase)}"]
    path = ROOT / "config" / "intent.toml"
    text = path.read_text()
    marker = "\n# ---- generated intent examples v2"
    if marker in text:
        text = text[:text.index(marker)]
    path.write_text(text.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(f"narrator variants: {total} across {len(bank)} categories; "
          f"intent examples v2: {len(examples)}")


if __name__ == "__main__":
    main()
