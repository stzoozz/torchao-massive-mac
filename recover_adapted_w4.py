"""Train and pack matched recovery arms from the task-adapted, dense checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from run_precision_study import ASSETS, FUSED, OUT, RECOVERY, ROOT, STRONG, STRONG_RECOVERY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strong", action="store_true", help="Use the reference trained on 6,144 examples")
    args = parser.parse_args()
    checkpoint, destination = (STRONG, STRONG_RECOVERY) if args.strong else (FUSED, RECOVERY)
    record = json.loads((ROOT / "results" / f"{checkpoint.name}-training.json").read_text())
    excluded = {row["id"] for row in record["training_records"]}
    data = ASSETS / "massive/work"
    pool = ASSETS / f"{checkpoint.name}-recovery-input.jsonl"
    rows = [row for row in (data / "train.jsonl").read_text().splitlines() if json.loads(row)["id"] not in excluded]
    pool.write_text("\n".join(rows) + "\n")
    training_log = destination / "training.json"
    if not training_log.exists():
        subprocess.run([sys.executable, "-u", str(ROOT / "qat_recovery.py"),
                        "--checkpoint", str(checkpoint), "--train", str(pool), "--ontology", str(data / "ontology.json"),
                        "--output-dir", str(destination), "--examples", "128", "--steps", "128", "--seed", "263",
                        "--lr", "0.0001"], check=True)
    log = json.loads(training_log.read_text())
    if log["training_file_sha256"] != hashlib.sha256(pool.read_bytes()).hexdigest():
        raise ValueError("Recovery artifacts were trained with a different dataset")
    sampled = [row["id"] for row in log["training_records_in_order"]]
    if len(set(sampled)) != 128 or set(sampled) & excluded:
        raise ValueError("Recovery and BF16 adaptation training panels must be disjoint")
    log["source_adapted_weight_sha256"] = record["model_sha256"]
    log["excluded_bf16_training_ids"] = len(excluded)
    OUT.mkdir(parents=True, exist_ok=True)
    name = "strong-w4-training.json" if args.strong else "adapted-w4-training.json"
    (OUT / name).write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
