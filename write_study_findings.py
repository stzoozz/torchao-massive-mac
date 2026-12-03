"""Render an English summary from verified serial and batched study aggregates."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
STUDY = RESULTS / "precision-study"
DEFAULT_OUTPUT = STUDY / "findings.md"
DATASETS = {"massive-strong": "MASSIVE en-US", "snips-adapted": "SNIPS English"}
LABELS = {
    "original-bf16": "Released BF16", "adapted-bf16": "Tuned BF16",
    "adapted-w8": "W8", "adapted-w6": "W6", "adapted-w4": "W4",
    "adapted-mixed": "W8 attention, W4 MLP", "adapted-selected": "W8 sensitive groups, W4 elsewhere",
    "adapted-w4-control": "W4 after ordinary recovery", "adapted-w4-qat": "W4 after QAT",
    "adapted-w4-emb8": "W4 with W8 tied embedding", "adapted-w4-emb4": "W4 with W4 tied embedding",
}


def read(path):
    return json.loads(path.read_text())


def correct(arm):
    return f"{arm['exact']}/{arm['samples']}" if arm else "—"


def render(serial, extended, fits):
    interim = serial["interim"] or extended["interim"] or any(
        not payload["studies"][dataset]["complete"] for dataset in DATASETS for payload in (serial, extended)
    )
    title = "Interim Qwen3-1.7B precision study" if interim else "Qwen3-1.7B precision study"
    stage = "Only available observations are shown. An em dash indicates an unavailable estimate." if interim else ""
    lines = [
        f"# {title}", "",
        "On an Apple M4 with 32 GiB unified memory, we compared the released model, BF16 LoRA task adaptation "
        "and packed MLX deployments on short English assistant requests. Strict correctness requires the "
        "right intent, every slot and a valid output schema.",
        "",
        "The single-request protocol schedules 48 requests per dataset and measures warm, end-to-end P95 "
        "from raw input through decoded output. The batch-eight quality screen uses 192 additional development "
        "requests per dataset. Its 16 overlap checks are separate. Each accuracy column uses its own panel.",
        "",
    ]
    if stage:
        lines += [stage, ""]
    lines += [
        "| Dataset | Deployment | Batch-eight correct | Δ vs tuned BF16, pp [95% interval] "
        "| Batch-one correct | Batch-one P95, s | Weight GB |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    fit_notes = []
    for name, label in DATASETS.items():
        serial_study = serial["studies"][name]
        quality = extended["studies"][name]
        serial_arms = dict(serial_study["arms"])
        if name == "snips-adapted":
            original = serial["studies"]["snips"]["arms"].get("original-bf16")
            if original:
                serial_arms["original-bf16"] = original
        fit = fits[name]
        fit_notes.append(
            f"{label} used {len(fit['training_records']):,} training requests, "
            f"{len(fit['steps']):,} updates and {fit['trainable_parameters']:,} trainable parameters"
        )
        pairs = {p["candidate"]: p for p in quality["comparisons"] if p["reference"] == "adapted-bf16"}
        arm_names = set(serial_arms) | set(quality["arms"])
        if not arm_names:
            lines.append(f"| {label} | Awaiting verified measurements | — | — | — | — | — |")
        for arm in sorted(arm_names, key=list(LABELS).index):
            timed = serial_arms.get(arm)
            batch = quality["arms"].get(arm)
            fresh = batch["fresh"] if batch else None
            if timed and batch:
                for key in ("weight_bytes", "checkpoint_files_sha256", "overlay_sha256"):
                    if timed[key] != batch[key]:
                        raise ValueError(f"Mismatched {key} for {name}/{arm}")
                if timed.get("precision_mask_sha256") != batch.get("precision_mask_sha256"):
                    raise ValueError(f"Mismatched precision mask for {name}/{arm}")
                if set(timed["panel_ids"]).intersection(quality["fresh_ids"]):
                    raise ValueError(f"Fresh panel overlaps serial data for {name}/{arm}")
            source = timed or batch
            if arm.startswith("adapted-") and not all(
                source["checkpoint_files_sha256"].get(k) == v for k, v in fit["model_sha256"].items()
            ):
                raise ValueError(f"Wrong training metadata for {name}/{arm}")
            gb = source["weight_bytes"] / 1e9
            p95 = f"{timed['p95_ms']/1000:.2f}" if timed else "—"
            change = "Reference" if arm == "adapted-bf16" and fresh else "—"
            if arm in pairs:
                pair = pairs[arm]
                if not fresh or pair["paired_samples"] != fresh["samples"]:
                    raise ValueError(f"Inconsistent pair size for {name}/{arm}")
                lo, hi = pair["accuracy_change_95pct_pp"]
                change = f"{pair['accuracy_change_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"
            lines.append(f"| {label} | {LABELS[arm]} | {correct(fresh)} | {change} | "
                         f"{correct(timed)} | {p95} | {gb:.3f} |")
    lines += ["", ". ".join(fit_notes) + ".", "",
              "Weight GB counts stored model tensors and packing metadata in decimal gigabytes. "
              "The accuracy intervals resample paired fresh requests 4,000 times. They describe request-sampling "
              "uncertainty on each dataset. Power, hardware and repeat-run timing variation require separate evaluation.", ""]
    return lines, interim


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--serial", type=Path, default=STUDY/"summary.json")
    p.add_argument("--extended", type=Path, default=STUDY/"extra/summary.json")
    p.add_argument("--massive-fit", type=Path, default=RESULTS/"massive-bf16-lora6144-training.json")
    p.add_argument("--snips-fit", type=Path, default=RESULTS/"snips-bf16-lora1536-training.json")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    fits = {"massive-strong": read(args.massive_fit), "snips-adapted": read(args.snips_fit)}
    lines, interim = render(read(args.serial), read(args.extended), fits)
    if interim and args.out.resolve() == DEFAULT_OUTPUT.resolve():
        p.error("Use an interim destination for incomplete input data.")
    links = [(args.serial, "Single-request measurements"), (args.extended, "Batched quality measurements"),
             (args.massive_fit, "MASSIVE training record"), (args.snips_fit, "SNIPS training record")]
    lines.append(" · ".join(f"[{label}]({os.path.relpath(path, args.out.parent)})" for path, label in links))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
