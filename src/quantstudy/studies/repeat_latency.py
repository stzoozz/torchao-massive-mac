"""Repeat MLX latency on 24 identical fresh MASSIVE requests, rotating BF16/W8/W6."""

import argparse
import fcntl
import json
import re
import subprocess
import sys
import time
from statistics import median

from quantstudy.data.records import raw_jsonl, write_text
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt
from quantstudy.paths import DATA, RESULTS, ROOT
from quantstudy.provenance import file_digest
from quantstudy.studies.design import ORIGINAL, OUT, STRONG, STUDIES
from quantstudy.validation.precision import (
    check_fields,
    checkpoint_hashes,
    digest,
    expected_layout,
    id_digest,
    read,
    verified_block,
)
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order

DEST = OUT / "repeat-edge-latency"
SEED = STUDIES["massive-strong"][1]
OFFSET, COUNT, WARMUP = 496, 24, 3
ORDER = (("bf16", "w8", "w6"), ("w8", "w6", "bf16"), ("w6", "bf16", "w8"))
# Recorded keys describe the checkout used for each measurement, including legacy runs.
LEGACY_SOURCES = {"adapted_benchmark.py", "mlx_backend.py", "request_timing.py", "workload.py"}
SOURCE_FILES = (
    "src/quantstudy/data/records.py",
    "src/quantstudy/evaluation/precision.py",
    "src/quantstudy/evaluation/protocol.py",
    "src/quantstudy/evaluation/timing.py",
    "src/quantstudy/backends/mlx.py",
    "src/quantstudy/backends/mlx_precision.py",
    "src/quantstudy/paths.py",
    "src/quantstudy/provenance.py",
    "src/quantstudy/scoring.py",
    "src/quantstudy/workload.py",
)


def source_hashes():
    return {name: file_digest(ROOT / name) for name in SOURCE_FILES}


def input_panel():
    records = raw_jsonl(DATA / "validation.jsonl")
    gold = {row["id"]: row for row in records}
    ordered = stable_order(gold, SEED)
    ids, warm = ordered[OFFSET:OFFSET + COUNT], ordered[-WARMUP:]
    if len(records) != len(gold) or len(ids) != COUNT or set(ids) & set(warm):
        raise ValueError("Invalid repeat panel, duplicated source IDs or warmup overlap")
    return gold, {
        "dataset": "MASSIVE en-US Work-dev", "seed": SEED, "offset": OFFSET,
        "ordered_panel_ids": ids, "panel_sha256": id_digest(ids), "ordered_warmup_ids": warm,
        "checkpoint": STRONG.name, "inference_path": PRECISION_INFERENCE_PATH,
        "order": ORDER, "batch_size": 1, "max_new_tokens": MAX_TOKENS,
    }


def run_or_verify(report_only):
    gold, plan = input_panel()
    panel = plan["ordered_panel_ids"]
    prompt = Prompt(ORIGINAL, read(DATA / "ontology.json"))
    lengths = {i: len(prompt.encode(gold[i]["text"])) for i in panel}
    fit = read(RESULTS / f"{STRONG.name}-training.json")
    weights = checkpoint_hashes(STRONG, fit, check_disk=True)
    common = {
        "backend": "mlx", "inference_path": PRECISION_INFERENCE_PATH,
        "checkpoint": STRONG.name, "checkpoint_files_sha256": weights, "overlay": None,
        "overlay_sha256": None, "seed": SEED, "split": "validation", "offset": OFFSET,
        "samples": COUNT, "warmup": WARMUP, "max_new_tokens": MAX_TOKENS,
        "tokenizer_files_sha256": {name: digest(ORIGINAL / name) for name in
                                   ("tokenizer.json", "tokenizer_config.json", "generation_config.json")},
        "data_sha256": digest(DATA / "validation.jsonl"), "ontology_sha256": digest(DATA / "ontology.json"),
    }
    runs = {mode: [] for mode in ORDER[0]}
    previous_end = 0
    runtime = None
    schedule = [
        (round_index, position, mode, DEST / "blocks" / f"round-{round_index}-{position}-{mode}")
        for round_index, order in enumerate(ORDER, 1)
        for position, mode in enumerate(order, 1)
    ]
    completed = [(path / "execution.json").is_file() for _, _, _, path in schedule]
    if completed != sorted(completed, reverse=True):
        raise ValueError("A missing execution receipt precedes a completed run in the repeat series")
    for round_index, position, mode, path in schedule:
        receipt = path / "execution.json"
        if not receipt.is_file():
            if report_only:
                raise ValueError(f"Missing completed run {path.name}")
            sources = source_hashes()
            if runtime is not None and sources != runtime["source_sha256"]:
                raise ValueError(f"The benchmark source changed before {path.name}; "
                                 "resuming this series would mix implementations")
            if path.exists():
                backup = ROOT / ".cache" / "interrupted-edge-latency"
                backup.mkdir(parents=True, exist_ok=True)
                path.rename(backup / f"{path.name}-{time.time_ns()}")
            print(f"Round {round_index}, position {position}: {mode}", flush=True)
            stamp = time.time_ns()
            subprocess.run([
                sys.executable, "-u", "-m", "quantstudy.evaluation.precision", "--checkpoint", str(STRONG),
                "--tokenizer", str(ORIGINAL), "--data", str(DATA), "--mode", mode, "--seed", SEED,
                "--offset", str(OFFSET), "--count", str(COUNT), "--warmup", str(WARMUP), "--out", str(path),
            ], check=True)
            if source_hashes() != sources:
                raise ValueError(f"The benchmark source changed during {path.name}")
            write_text(receipt, json.dumps({
                "round": round_index, "position": position, "mode": mode,
                "start_ns": stamp, "end_ns": time.time_ns(), "source_sha256": sources,
                "warmup_ids": plan["ordered_warmup_ids"],
            }, indent=2) + "\n")
        trace = read(receipt)
        check_fields(trace, {"round": round_index, "position": position, "mode": mode,
                             "warmup_ids": plan["ordered_warmup_ids"]}, path)
        if not previous_end <= trace["start_ns"] < trace["end_ns"]:
            raise ValueError(f"Runs were interrupted, overlapped or executed out of order at {path}")
        previous_end = trace["end_ns"]
        expected = {**common, "mode": mode, **expected_layout(STRONG, mode, weights)}
        report, rows = verified_block(path, expected, gold, lengths, panel)
        sources = trace["source_sha256"]
        if not isinstance(sources, dict) or sources.keys() not in (LEGACY_SOURCES, set(SOURCE_FILES)) or not all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in sources.values()
        ):
            raise ValueError(f"Invalid source digest manifest in {receipt}")
        environment = {"packages": report["packages"], "platform": report["platform"],
                       "source_sha256": sources}
        if runtime is None:
            runtime = environment
        if environment != runtime:
            raise ValueError(f"Software or hardware configuration changed in {path}")
        runs[mode].append((report, rows))
    return plan, common, runtime, runs


def repeated_metrics(records):
    summaries = [report for report, _ in records]
    p95s = [report["p95_ms"] for report in summaries]
    same_output = same_correct = 0
    spreads = []
    for measured in zip(*(rows for _, rows in records)):
        if len({r["id"] for r in measured}) != 1:
            raise ValueError("Repeat rows are misaligned")
        same_output += len({(r["output"], r["output_tokens"], r["reached_eos"]) for r in measured}) == 1
        same_correct += len({r["exact"] for r in measured}) == 1
        elapsed = [r["latency_ms"] for r in measured]
        spreads.append(max(elapsed) - min(elapsed))
    return {
        "weight_bytes": summaries[0]["weight_bytes"],
        "round_p95_ms": p95s, "median_round_p95_ms": median(p95s),
        "p95_range_ms": max(p95s) - min(p95s),
        "median_per_request_max_minus_min_ms": median(spreads),
        "same_output_three_rounds": same_output, "same_correctness_three_rounds": same_correct,
        "round_exact": [s["exact"] for s in summaries],
        "round_generated_tokens": [s["output_tokens"] for s in summaries],
        "round_power_source": [[s["power_source_start"], s["power_source_end"]] for s in summaries],
    }


def summarize(report_only=False):
    plan, common, runtime, runs = run_or_verify(report_only)
    metrics = {mode: repeated_metrics(results) for mode, results in runs.items()}
    baseline = metrics["bf16"]
    for arm in metrics.values():
        ratios = [a / b for a, b in zip(baseline["round_p95_ms"], arm["round_p95_ms"])]
        arm["median_block_p95_speedup_vs_bf16"] = baseline["median_round_p95_ms"] / arm["median_round_p95_ms"]
        arm["round_speedup_vs_bf16"] = ratios
        arm["rounds_faster_than_bf16"] = sum(r > 1 for r in ratios)
    result = {"plan": plan, "shared_provenance": common, "runtime": runtime, "modes": metrics}
    lines = [
        "# Repeat latency on the Apple M4", "",
        "Each mode processes the same 24 fresh MASSIVE Work-dev requests in three rounds. Each run reloads "
        "the fitted MLX model and warms up on three other utterances. P95 is the second-slowest observed "
        "raw-text-to-decoded-output request in each block. The main statistic is the median of the three block P95s.", "",
        "| Mode | P95 round 1 (s) | Round 2 | Round 3 | Median P95 (s) | Speedup vs BF16 | "
        "Identical outputs | Correct per round |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, arm in metrics.items():
        values = " | ".join(f"{ms/1000:.3f}" for ms in arm["round_p95_ms"])
        exact = ", ".join(str(n) for n in arm["round_exact"])
        lines.append(f"| {mode.upper()} | {values} | {arm['median_round_p95_ms']/1000:.3f} | "
                     f"{arm['median_block_p95_speedup_vs_bf16']:.2f}× | "
                     f"{arm['same_output_three_rounds']}/{COUNT} | {exact} |")
    lines += ["", "Early, middle and late positions rotate across modes. These repeats "
              "assess within-device variability on 24 unique requests. Some thermal or background drift may remain.", "",
              "Run order was " + " / ".join(" → ".join(mode.upper() for mode in order) for order in ORDER) + "."]
    write_text(DEST / "summary.json", json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    write_text(DEST / "summary.md", "\n".join(lines) + "\n")
    print(DEST / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="Verify the nine completed blocks and write reports")
    group.add_argument("--plan", action="store_true", help="Print the predetermined panel and order without inference")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(input_panel()[1], indent=2))
        return
    lock_dir = ROOT / ".cache" / "precision-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "repeat-edge-latency.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summarize(args.report)


if __name__ == "__main__":
    main()
