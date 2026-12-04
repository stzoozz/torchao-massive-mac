"""Stage the original seven-intent Snips corpus for the joint intent/slot scorer."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

from quantstudy.data.records import (
    json_text,
    normalized,
    ontology,
    semantic_key,
    summarize,
    write_text,
)
from quantstudy.paths import ASSETS, RESULTS
from quantstudy.workload import stable_order

UPSTREAM = "https://github.com/snipsco/nlu-benchmark"
REVISION = "b86ac7f1577868c42158d0dec77db50956046696"
FOLDER = "2017-06-custom-intent-engines"
# Git blob IDs of each upstream training and validation file at REVISION.
BLOBS = {
    "AddToPlaylist": ("ef7187d56c0f043ff5fe729613e2f376c9af3abd", "2b92bb09182bbb253ff8282afa69ac62d1167b90"),
    "BookRestaurant": ("c911b9ce8acf0ea9ecae067476d2644e2f389887", "74c37e372facdff494e0dcb900cef2c9721dde2c"),
    "GetWeather": ("2ffc13b91c5676a34db11978cc0d1ff5d5813aac", "0dceb1a008d7e52c0b51cd4e5d5b23136624b5ca"),
    "PlayMusic": ("5edfe98915eec8b920c120e6396e93c81ff39556", "d041130c5a4080a45449a357430f01241c3fb593"),
    "RateBook": ("8d8357fa18c1691398f7946e4c029fb6423e6dd4", "1bf3c57098d1388387982cab156dfcd281745129"),
    "SearchCreativeWork": ("48564af826e0471c8baf921db3046f2f53c9c927", "d9fb087d5be5590db61ae733fa261b541f01f3e6"),
    "SearchScreeningEvent": ("4cdf0679de1ff75d6cc5d9a88a964a0972413d1a", "76d0d098b2c33282993bbd8b299d04e88df4cc92"),
}


def load_rows(intent, split, filename, blob_id, cache):
    url = f"https://raw.githubusercontent.com/snipsco/nlu-benchmark/{REVISION}/{FOLDER}/{intent}/{filename}"
    path = cache / filename
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    header = f"blob {len(raw)}\0".encode()
    if hashlib.sha1(header + raw).hexdigest() != blob_id:
        raise ValueError(f"Unexpected upstream content for {filename}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    # The PlayMusic training file contains one CESU-8 surrogate pair. Restore
    # the intended Unicode scalar; strict UTF-16 decoding rejects lone surrogates.
    text = raw.decode("utf-8-sig", "surrogatepass")
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le")
    data = json.loads(text)
    if set(data) != {intent}:
        raise ValueError(f"Unexpected intent keys in {filename}")
    rows = []
    for index, item in enumerate(data[intent]):
        segments = item["data"]
        if any(set(segment) not in ({"text"}, {"text", "entity"}) for segment in segments):
            raise ValueError(f"Unexpected segment schema in {filename} row {index}")
        rows.append({
            "id": f"snips/{split}/{intent}/{index}",
            "intent": intent,
            "text": "".join(segment["text"] for segment in segments),
            "slots": [{"name": s["entity"], "value": s["text"]} for s in segments if "entity" in s],
        })
    return rows, {"url": url, "rows": len(rows), "git_blob": blob_id, "sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS / "snips")
    parser.add_argument("--manifest", type=Path, default=RESULTS / "snips-manifest.json")
    args = parser.parse_args()
    source = {"train": [], "validation": []}
    inputs = {}
    for intent, (training_blob, validation_blob) in BLOBS.items():
        for split, name, blob in (
            ("train", f"train_{intent}_full.json", training_blob),
            ("validation", f"validate_{intent}.json", validation_blob),
        ):
            rows, inputs[name] = load_rows(intent, split, name, blob, args.output_dir / "source")
            source[split].extend(rows)

    annotations = defaultdict(set)
    for rows in source.values():
        for row in rows:
            annotations[normalized(row["text"])].add(semantic_key(row))
    ambiguous = {text for text, labels in annotations.items() if len(labels) > 1}
    # Give official validation precedence. No normalized text may occur twice
    # within or across any staged split. Drop conflicting golds everywhere.
    seen = set()
    retained = {"train": [], "validation": []}
    for split in ("validation", "train"):
        for row in source[split]:
            key = normalized(row["text"])
            if key and key not in seen and key not in ambiguous:
                retained[split].append(row)
                seen.add(key)
    dev_ids = set()
    for intent in BLOBS:
        ids = [r["id"] for r in retained["train"] if r["intent"] == intent]
        dev_ids.update(stable_order(ids, "snips/work-dev/v1")[:100])
    staged = {
        "work/train.jsonl": [r for r in retained["train"] if r["id"] not in dev_ids],
        "work/validation.jsonl": [r for r in retained["train"] if r["id"] in dev_ids],
        "judge/test.jsonl": retained["validation"],
    }
    train_ontology = ontology(staged["work/train.jsonl"])
    outputs = {}
    for name, rows in staged.items():
        current_ontology = ontology(rows)
        if any(set(values) - set(train_ontology[key]) for key, values in current_ontology.items()):
            raise ValueError(f"Unseen labels in {name}")
        serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_text(args.output_dir / name, serialized)
        outputs[name] = {**summarize(rows), "sha256": hashlib.sha256(serialized.encode()).hexdigest()}
    write_text(args.output_dir / "work/ontology.json", json_text(train_ontology))
    manifest = {
        "dataset": "Snips NLU benchmark, June 2017 custom intent engines, English",
        "source": f"{UPSTREAM}/tree/{REVISION}/{FOLDER}",
        "source_revision": REVISION,
        "license": "CC0-1.0",
        "license_url": f"{UPSTREAM}/blob/{REVISION}/LICENSE",
        "citation": "Coucke, Alice, et al. (2018). Snips Voice Platform: an embedded Spoken Language Understanding system for private-by-design voice interfaces. https://arxiv.org/abs/1805.10190",
        "protocol": "Local joint intent and all-slot exact match on all seven intents with the MASSIVE scoring code. Source benchmark metrics used separate per-intent systems.",
        "serialization": "Concatenate upstream text segments verbatim; annotated entity and segment text become slot name and copied value. Restore UTF-8/CESU-8 Unicode scalars.",
        "partitioning": "Remove ambiguous normalized inputs globally. Deduplicate normalized utterances, preserving validation then training source order. Assign 100 records per intent from original training to Work development by SHA256 order (snips/work-dev/v1). Reserve all cleaned official validation for Judge. The upstream does not provide a test split here.",
        "ambiguous_normalized_inputs_removed": len(ambiguous),
        "inputs": inputs,
        "outputs": outputs,
        "ontology": train_ontology,
    }
    write_text(args.manifest, json_text(manifest))
    print({name: len(rows) for name, rows in staged.items()})


if __name__ == "__main__":
    main()
