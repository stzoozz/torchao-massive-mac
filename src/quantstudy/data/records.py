"""Common record normalization, dataset summaries and serialization for both corpora."""

import json
import os
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path


def raw_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def semantic_key(record):
    slots = tuple(sorted((s["name"], normalized(s["value"])) for s in record["slots"]))
    return record["intent"], slots


def ontology(rows):
    return {
        "intents": sorted({r["intent"] for r in rows}),
        "slot_names": sorted({s["name"] for r in rows for s in r["slots"]}),
    }


def summarize(rows):
    counts = Counter(r["intent"] for r in rows)
    repeated_names = sum(
        len({s["name"] for s in r["slots"]}) < len(r["slots"]) for r in rows
    )
    return {
        "rows": len(rows),
        "unique_normalized_inputs": len({normalized(r["text"]) for r in rows}),
        "distinct_intents": len(counts),
        "distinct_slot_names": len(ontology(rows)["slot_names"]),
        "rows_without_slots": sum(not r["slots"] for r in rows),
        "rows_with_repeated_slot_names": repeated_names,
        "min_rows_among_present_intents": min(counts.values()),
        "max_rows_among_present_intents": max(counts.values()),
    }


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        temp.chmod(0o644)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
