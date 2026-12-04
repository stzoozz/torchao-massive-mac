"""Strict JSON and intent/slot matching shared with the proposal evaluator."""

import json
import unicodedata


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def parse_json(text):
    return json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def require_keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"expected an object with fields {', '.join(keys)}")


def nonempty_string(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def semantic_value(intent, slots):
    nonempty_string(intent, "intent")
    if not isinstance(slots, list):
        raise ValueError("slots must be an array")
    normalized = []
    for slot in slots:
        require_keys(slot, ("name", "value"))
        name = nonempty_string(slot["name"], "slot name")
        value = nonempty_string(slot["value"], "slot value")
        value = unicodedata.normalize("NFC", value).casefold()
        value = unicodedata.normalize("NFC", " ".join(value.split()))
        normalized.append((name, value))
    return intent, tuple(sorted(normalized))
