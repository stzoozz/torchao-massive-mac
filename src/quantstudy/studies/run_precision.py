"""Run paired Apple GPU precision trials, rotating their order across disjoint blocks."""
import argparse
import fcntl
import json
import subprocess
import sys
import time

from quantstudy.data.records import raw_jsonl
from quantstudy.paths import ASSETS, ROOT
from quantstudy.studies.design import ORIGINAL, OUT, STUDIES
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order


def run(study, only_arms=(), only_blocks=()):
    arms, seed, start, blocks, count = STUDIES[study]
    data = ASSETS / study.split("-")[0] / "work"
    records = raw_jsonl(data / "validation.jsonl")
    ordered = stable_order((row["id"] for row in records), seed)
    names = list(arms)
    if set(only_arms) - set(names) or set(only_blocks) - set(range(blocks)):
        raise ValueError("Unknown study arm or block")
    for block in range(blocks):
        if only_blocks and block not in only_blocks:
            continue
        shift = block * len(arms) // blocks
        block_order = names[shift:] + names[:shift]
        offset = start + block * count
        for arm in block_order:
            if only_arms and arm not in only_arms:
                continue
            target = OUT / study / "blocks" / f"{block}-{arm}"
            expected = ordered[offset:offset+count]
            checkpoint, mode, overlay = arms[arm]
            def verify():
                summary = json.loads((target / "summary.json").read_text())
                rows = raw_jsonl(target / "requests.jsonl")
                if summary["samples"] != count or [row["id"] for row in rows] != expected:
                    raise ValueError(f"Incorrect IDs in {target}")
                fields = {"mode": mode, "inference_path": PRECISION_INFERENCE_PATH,
                          "checkpoint": checkpoint.name, "offset": offset, "seed": seed,
                          "overlay": overlay.name if overlay else None}
                if any(summary.get(key) != value for key, value in fields.items()):
                    raise ValueError(f"Saved block setup differs from the requested trial in {target}")
            if (target / "summary.json").exists():
                verify()
                continue
            if target.exists():
                backup = ROOT / ".cache" / "interrupted-precision-study"
                backup.mkdir(parents=True, exist_ok=True)
                target.rename(backup / f"{study}-{target.name}-{time.time_ns()}")
            cmd = [sys.executable, "-u", "-m", "quantstudy.evaluation.precision",
                   "--checkpoint", str(checkpoint), "--tokenizer", str(ORIGINAL),
                   "--data", str(data), "--mode", mode, "--seed", seed,
                   "--offset", str(offset), "--count", str(count), "--warmup", "3",
                   "--out", str(target)]
            if overlay is not None:
                cmd.extend(["--overlay", str(overlay)])
            if mode == "w4-selected-w8" and not (OUT / "strong-mixed-mask.json").exists():
                subprocess.run([sys.executable, "-u", "-m", "quantstudy.quantization.mlx_calibration"], check=True)
            print(f"{study} block {block + 1}/{blocks}, {arm}", flush=True)
            subprocess.run(cmd, check=True)
            verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--arms", nargs="+", help="Evaluate a subset, preserving its prescribed order")
    parser.add_argument("--blocks", nargs="+", type=int, help="Evaluate a subset of zero-based blocks")
    args = parser.parse_args()
    lock_dir = ROOT / ".cache" / "precision-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{args.study}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.study, args.arms or (), args.blocks or ())
