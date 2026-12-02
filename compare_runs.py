"""Compare one pair of completed runs on exactly the same Work-dev requests."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean, median
from math import ceil

from semantic_score import parse_json, require_keys, semantic_value


def load_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    rows = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    if len(rows) != summary["samples"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete run or duplicate ID")
    return summary, rows


def slot_stats(rows):
    hits = guesses = gold_count = empty_predictions = 0
    for r in rows:
        gold = Counter(semantic_value(r["gold_intent"], r["gold_slots"])[1])
        try:
            o = parse_json(r["output"])
            require_keys(o, ("intent", "slots"))
            pred = Counter(semantic_value(o["intent"], o["slots"])[1])
        except (ValueError, RecursionError):
            pred = Counter()
        hits += (pred & gold).total()
        guesses += pred.total()
        gold_count += gold.total()
        empty_predictions += bool(gold) and not pred
    return {"correct_slots":hits,"predicted_slots":guesses,"gold_slots":gold_count,
            "slot_micro_f1":2*hits/max(1,guesses+gold_count),
            "missed_all_when_slots_expected":empty_predictions}


def compare(left, right):
    a, ar = load_run(left)
    b, br = load_run(right)
    if [r["id"] for r in ar] != [r["id"] for r in br] or a["panel_sha256"] != b["panel_sha256"]:
        raise ValueError("Paired runs must have identical IDs and order")
    changes = [int(y["exact"])-int(x["exact"]) for x,y in zip(ar,br)]
    gain,loss = changes.count(1),changes.count(-1)
    rng = random.Random(17)
    boot = sorted(100*mean(rng.choices(changes,k=len(changes))) for _ in range(4000))
    # Keep a request paired across both arms and retain the size of each timing block.
    group_size = a.get("block_size", len(ar))
    if group_size != b.get("block_size", len(br)) or len(ar) % group_size:
        raise ValueError("Inconsistent timing blocks")
    paired_ms = [(x["latency_ms"], y["latency_ms"]) for x, y in zip(ar, br)]
    blocks = [paired_ms[i:i + group_size] for i in range(0, len(ar), group_size)]
    p95_index = ceil(len(ar)*0.95) - 1
    speed_ratios = []
    for _ in range(4000):
        timing_sample = [pair for block in blocks for pair in rng.choices(block, k=group_size)]
        ref_times, candidate_times = zip(*timing_sample)
        speed_ratios.append(sorted(ref_times)[p95_index] / sorted(candidate_times)[p95_index])
    speed_ratios.sort()
    return {
        "reference":left.name,"candidate":right.name,"n":len(changes),
        "joint_accuracy_change_pp":100*mean(changes),"regained":gain,"lost":loss,
        "paired_bootstrap_95pct_pp":[boot[99],boot[3899]],
        "reference_slots":slot_stats(ar),"candidate_slots":slot_stats(br),
        "p95_speedup":a["p95_ms"]/b["p95_ms"],
        "paired_request_bootstrap_p95_speedup_95pct":[speed_ratios[99],speed_ratios[3899]],
        "weight_reduction_pct":100*(1-b["weight_bytes"]/a["weight_bytes"]),
        "median_paired_latency_ratio":median(x["latency_ms"]/y["latency_ms"] for x,y in zip(ar,br)),
        "examples_changed":[{"text":x["text"],"gold":{"intent":x["gold_intent"],"slots":x["gold_slots"]},
                             "reference":x["output"],"candidate":y["output"],"regained":c==1}
                            for x,y,c in zip(ar,br,changes) if c][:6],
    }


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference",type=Path)
    ap.add_argument("candidate",type=Path)
    args=ap.parse_args()
    print(json.dumps(compare(args.reference,args.candidate),indent=2,ensure_ascii=False))
