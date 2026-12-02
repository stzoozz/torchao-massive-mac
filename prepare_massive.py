"""Audit the pinned MASSIVE en-US parquet files and optionally build task inputs.

Requires Python 3.10+ and pyarrow. With no arguments, prints aggregate JSON to
stdout. --source-dir reads train.parquet, validation.parquet and test.parquet
locally. --output-dir writes the disjoint split view into work/ and judge/.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq


REPOSITORY = "https://huggingface.co/datasets/AmazonScience/massive"
REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"
DOCUMENTATION_REVISION = "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"
SPLITS = {
    "train": ("train", 11514, "9c8b3ce8a96ec3b0d4aee104d8778d9f6bacdbd18f2cea232f6d8333d24401b1"),
    "validation": ("dev", 2033, "cf22bf142963c86ee164c5bb1fe22c67c1261df5c52dfd7217ea87b977c7bb43"),
    "test": ("test", 2974, "c418da9a5f3a7425b5cf44941bcea032a31040dbda2da85e0dd9323785c7731e"),
}
SPAN = re.compile(r"\[\s*([a-z][a-z0-9_]*)\s*:\s*([^\[\]]+?)\s*\]")


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def semantic_key(record):
    slots = tuple(sorted((s["name"], normalized(s["value"])) for s in record["slots"]))
    return record["intent"], slots


def read_split(split, source_dir):
    partition, expected_rows, expected_sha = SPLITS[split]
    url = f"{REPOSITORY}/resolve/{REVISION}/en-US/{split}/0000.parquet"
    if source_dir:
        data = (source_dir / f"{split}.parquet").read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"{split}: parquet SHA-256 mismatch")
    table = pq.read_table(pa.BufferReader(data))
    if table.num_rows != expected_rows:
        raise ValueError(f"{split}: expected {expected_rows} source rows, found {table.num_rows}")
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    intent_names = features["intent"]["names"]
    rows = []
    columns = ["id", "locale", "partition", "utt", "annot_utt", "intent"]
    for row in table.select(columns).to_pylist():
        if row["locale"] != "en-US" or row["partition"] != partition:
            raise ValueError(f"{split}: unexpected locale or partition on ID {row['id']}")
        text = row["utt"]
        annotated = row["annot_utt"]
        reconstructed = SPAN.sub(lambda m: m[2], annotated)
        if "[" in reconstructed or "]" in reconstructed or reconstructed != text:
            raise ValueError(f"{split}: unexpected annotation syntax on ID {row['id']}")
        if not 0 <= row["intent"] < len(intent_names):
            raise ValueError(f"{split}: out-of-range intent on ID {row['id']}")
        rows.append({
            "id": row["id"],
            "text": text,
            "intent": intent_names[row["intent"]],
            "slots": [{"name": m[1], "value": m[2]} for m in SPAN.finditer(annotated)],
        })
    return rows, {"url": url, "sha256": expected_sha, "bytes": len(data)}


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


def split_validation(rows):
    def assignment_hash(row):
        return hashlib.sha256(("openrsi-qat-v1/dev/" + row["id"]).encode("utf-8")).digest()

    ordered = sorted(rows, key=assignment_hash)
    return ordered[: len(ordered) // 2], ordered[len(ordered) // 2 :]


def prepare(source_dir):
    assets, raw_stats, retained, gold_by_split = {}, {}, {}, {}
    all_ids, previous_inputs = set(), set()
    for split in SPLITS:
        rows, assets[split] = read_split(split, source_dir)
        ids = {r["id"] for r in rows}
        if len(ids) != len(rows) or ids & all_ids:
            raise ValueError(f"{split}: repeated row ID inside or across official splits")
        all_ids.update(ids)
        gold = defaultdict(set)
        for row in rows:
            gold[normalized(row["text"])].add(semantic_key(row))
        ambiguous = {text for text, labels in gold.items() if len(labels) > 1}
        kept, seen = [], set()
        for row in rows:
            key = normalized(row["text"])
            if key not in previous_inputs and key not in ambiguous and key not in seen:
                kept.append(row)
                seen.add(key)
        raw_stats[split] = {
            **summarize(rows),
            "ambiguous_inputs_within_split": len(ambiguous),
            "rows_with_text_seen_in_earlier_official_splits": sum(
                normalized(r["text"]) in previous_inputs for r in rows
            ),
        }
        previous_inputs.update(gold)
        gold_by_split[split] = gold
        retained[split] = kept
    overlaps = {}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        a, b = gold_by_split[left], gold_by_split[right]
        shared = a.keys() & b.keys()
        overlaps[f"{left}__{right}"] = {
            "shared_normalized_inputs": len(shared),
            "shared_inputs_with_conflicting_gold": sum(len(a[k] | b[k]) > 1 for k in shared),
        }
    train_ontology = ontology(retained["train"])
    unseen = {}
    for split in ("validation", "test"):
        vocabulary = ontology(retained[split])
        unseen[split] = {k: sorted(set(values) - set(train_ontology[k])) for k, values in vocabulary.items()}
    report = {
        "dataset": "MASSIVE 1.1 en-US",
        "license": "CC BY 4.0",
        "source_card": f"{REPOSITORY}/blob/{DOCUMENTATION_REVISION}/README.md",
        "parquet_revision": REVISION,
        "assets": assets,
        "record_schema": "id: source string; text: original utt; intent: parquet ClassLabel name; slots: ordered list of {name, value}, using literal annotated spans",
        "input_normalization": "Unicode NFC, casefold, strip/collapse Unicode whitespace",
        "canonical_gold": "case-sensitive intent; multiset of (case-sensitive slot name, normalized surface value); multiplicity retained",
        "selection": "Process train, validation, test in order. Exclude all input texts occurring in an earlier official partition and texts with multiple golds within the current partition. Among equivalent same-gold rows retain the first in source order.",
        "official_partition_stats": raw_stats,
        "official_partition_overlap": overlaps,
        "disjoint_partition_stats": {s: summarize(rows) for s, rows in retained.items()},
        "disjoint_gold_labels_absent_from_disjoint_train": unseen,
        "validation_assignment": "Sort the cleaned validation partition by SHA-256('openrsi-qat-v1/dev/' + string ID encoded in UTF-8). Divide in half: first half Work, second half Judge.",
    }
    work_val, judge_val = split_validation(retained["validation"])
    staged = {
        "work/train.jsonl": retained["train"],
        "work/validation.jsonl": work_val,
        "judge/validation.jsonl": judge_val,
        "judge/test.jsonl": retained["test"],
    }
    report["staged_partition_stats"] = {name: summarize(rows) for name, rows in staged.items()}
    return staged, train_ontology, report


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report-json", type=Path)
    args = parser.parse_args()
    staged, train_ontology, report = prepare(args.source_dir)
    if args.output_dir:
        for name, rows in staged.items():
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            write_text(args.output_dir / name, text)
        write_text(args.output_dir / "work" / "ontology.json", json_text(train_ontology))
    if args.report_json:
        write_text(args.report_json, json_text(report))
    else:
        print(json_text(report), end="")


if __name__ == "__main__":
    main()
