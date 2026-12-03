"""Run paired Apple GPU precision trials, rotating their order across disjoint blocks."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

from workload import PRECISION_INFERENCE_PATH, stable_order

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
OUT = ROOT / "results" / "precision-study"
ORIGINAL = ASSETS / "Qwen3-1.7B"
FUSED = ASSETS / "massive-bf16-lora768"
RECOVERY = ASSETS / "massive-adapted-w4-recovery"
STRONG = ASSETS / "massive-bf16-lora6144"
STRONG_RECOVERY = ASSETS / "massive-strong-w4-recovery"
SNIPS_FUSED = ASSETS / "snips-bf16-lora1536"

# Order and evaluation IDs chosen before running any of these trials.
MASSIVE_ARMS = {
    "adapted-bf16": (FUSED, "bf16", None),
    "adapted-w8": (FUSED, "w8", None),
    "adapted-w6": (FUSED, "w6", None),
    "adapted-w4": (FUSED, "w4", None),
    "original-bf16": (ORIGINAL, "bf16", None),
    "adapted-mixed": (FUSED, "w4-mlp-w8-attn", None),
    "adapted-w4-control": (FUSED, "w4", RECOVERY / "control.safetensors"),
    "adapted-w4-qat": (FUSED, "w4", RECOVERY / "qat.safetensors"),
    "adapted-w4-emb8": (FUSED, "w4-emb8", None),
    "adapted-w4-emb4": (FUSED, "w4-emb4", None),
}
SNIPS_ARMS = {f"original-{mode}": (ORIGINAL, mode, None) for mode in ("bf16", "w8", "w4")}
STRONG_ARMS = {
    name: (STRONG if ckpt == FUSED else ckpt, mode, STRONG_RECOVERY / overlay.name if overlay else None)
    for name, (ckpt, mode, overlay) in MASSIVE_ARMS.items()
    if name not in {"adapted-w4-emb8"}
}
STRONG_ARMS["adapted-selected"] = (STRONG, "w4-selected-w8", None)
SNIPS_ADAPTED_ARMS = {
    f"adapted-{mode}": (SNIPS_FUSED, mode, None) for mode in ("bf16", "w8", "w4", "w4-emb4")
}
STUDIES = {
    "massive": (MASSIVE_ARMS, "local-m4/work-dev/v1", 160, 4, 24),
    "massive-strong": (STRONG_ARMS, "local-m4/work-dev/v1", 256, 2, 24),
    "snips": (SNIPS_ARMS, "local-m4/snips-work-dev/v1", 0, 3, 16),
    "snips-adapted": (SNIPS_ADAPTED_ARMS, "local-m4/snips-work-dev/v1", 0, 3, 16),
}


def run(study, only_arms=(), only_blocks=()):
    arms, seed, start, blocks, count = STUDIES[study]
    data = ASSETS / study.split("-")[0] / "work"
    records = [json.loads(line) for line in (data / "validation.jsonl").read_text().splitlines()]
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
                rows = [json.loads(line) for line in (target / "requests.jsonl").read_text().splitlines()]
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
            cmd = [sys.executable, "-u", str(ROOT / "adapted_benchmark.py"),
                   "--checkpoint", str(checkpoint), "--tokenizer", str(ORIGINAL),
                   "--data", str(data), "--mode", mode, "--seed", seed,
                   "--offset", str(offset), "--count", str(count), "--warmup", "3",
                   "--out", str(target)]
            if overlay is not None:
                cmd.extend(["--overlay", str(overlay)])
            if mode == "w4-selected-w8" and not (OUT / "strong-mixed-mask.json").exists():
                subprocess.run([sys.executable, "-u", str(ROOT / "calibrate_mlx_groups.py")], check=True)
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
