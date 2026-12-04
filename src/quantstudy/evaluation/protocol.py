"""Shared prompt encoding, stopping budget and request scoring for both backends."""

import json
import math

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from quantstudy.scoring import parse_json, require_keys, semantic_value
from quantstudy.workload import messages_for

MAX_TOKENS = 192


class Prompt:
    def __init__(self, checkpoint, ontology):
        config = json.loads((checkpoint / "tokenizer_config.json").read_text())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                             extensions=["jinja2.ext.loopcontrols"])
        self.template = env.from_string(config["chat_template"])
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.ontology = ontology

    def encode(self, text):
        prompt = self.template.render(messages=messages_for(text, self.ontology),
                                      enable_thinking=False, add_generation_prompt=True)
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids


def scored(row, output):
    gold = semantic_value(row["intent"], row["slots"])
    try:
        obj = parse_json(output)
    except (ValueError, RecursionError):
        return False, False, False
    intent_correct = isinstance(obj, dict) and obj.get("intent") == row["intent"]
    try:
        require_keys(obj, ("intent", "slots"))
        value = semantic_value(obj["intent"], obj["slots"])
    except (ValueError, RecursionError):
        return False, intent_correct, False
    return value == gold, intent_correct, True


def percentile(values, pct):
    return sorted(values)[math.ceil(len(values) * pct / 100) - 1]
