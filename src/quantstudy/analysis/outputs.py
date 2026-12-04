"""Describe JSON formatting and intent errors in completed local benchmark runs."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from quantstudy.evaluation.runs import load_run
from quantstudy.scoring import parse_json, semantic_value


def distribution(values):
    values = sorted(values)
    return {
        "min": values[0], "median": median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1], "mean": mean(values),
    }


def analyze(directory):
    summary, rows = load_run(directory)
    errors = Counter()
    intents = Counter()
    format_examples = {}
    json_parseable = schema_valid = correct_intent = readable_intent = joint = fenced = 0
    correct_intent_with_valid_schema = 0

    for row in rows:
        text = row["output"].strip()
        # A complete Markdown wrapper can still contain a readable intent. It
        # always fails the public JSON-only output contract.
        fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.I | re.S)
        fenced += fence is not None
        try:
            obj = parse_json(text)
        except (ValueError, RecursionError):
            format_error = "markdown_fence" if fence else "invalid_json"
            obj = None
            if fence:
                try:
                    obj = parse_json(fence[1])
                except (ValueError, RecursionError):
                    pass
        else:
            json_parseable += 1
            format_error = None
            if not isinstance(obj, dict):
                format_error = "non_object_json"
            elif not {"intent", "slots"} == set(obj):
                format_error = "incorrect_top_level_keys"
            elif isinstance(obj["slots"], dict):
                format_error = "slots_as_dictionary"
            else:
                try:
                    pred = semantic_value(obj["intent"], obj["slots"])
                except (ValueError, RecursionError):
                    format_error = "invalid_intent_or_slot_items"
                else:
                    schema_valid += 1
                    correct_intent_with_valid_schema += pred[0] == row["gold_intent"]
                    joint += pred == semantic_value(row["gold_intent"], row["gold_slots"])
        if isinstance(obj, dict) and isinstance(obj.get("intent"), str):
            label = obj["intent"]
            readable_intent += 1
            correct_intent += label == row["gold_intent"]
            intents[label] += 1
        if format_error:
            errors[format_error] += 1
            format_examples.setdefault(format_error, row["id"])

    if (joint, schema_valid) != (summary["exact"], summary["schema_valid"]):
        raise ValueError(f"Raw-output recomputation disagrees with official scorer in {directory}")
    by_slots = {}
    for has_slots, group in ((False, "no_gold_slots"), (True, "one_or_more_gold_slots")):
        subset = [row for row in rows if bool(row["gold_slots"]) == has_slots]
        by_slots[group] = {"requests": len(subset), "strict_exact": sum(row["exact"] for row in subset)}
    return {
        "run": directory.name,
        "samples": len(rows),
        "raw_parseable_json": json_parseable,
        "strict_schema_valid": schema_valid,
        "joint_exact_match": joint,
        "joint_exact_by_gold_slot_presence": by_slots,
        "intent_field_readable_ignoring_schema": readable_intent,
        "intent_correct_ignoring_schema": correct_intent,
        "intent_correct_without_valid_schema": correct_intent - correct_intent_with_valid_schema,
        "predicted_intent_top5": dict(intents.most_common(5)),
        "format_failures": dict(errors.most_common()),
        "example_id_by_format_failure": format_examples,
        "markdown_fenced_outputs": fenced,
        "reached_eos": sum(r["reached_eos"] for r in rows),
        "input_tokens": distribution([r["input_tokens"] for r in rows]),
        "output_tokens_including_eos_when_present": distribution([r["output_tokens"] for r in rows]),
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("runs", type=Path, nargs="+", help="completed benchmark run directories")
    print(json.dumps([analyze(p) for p in args.parse_args().runs], indent=2, ensure_ascii=False))
