"""Train matched W4 recovery arms, or independently reproduce their packed tensors."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import deserialize

from quantstudy.paths import ASSETS, RESULTS
from quantstudy.provenance import checkpoint_files, file_digest, tokenizer_files
from quantstudy.studies.design import FUSED, OUT, RECOVERY, STRONG, STRONG_RECOVERY
from quantstudy.workload import stable_order


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as dest:
        json.dump(value, dest, indent=2, allow_nan=False)
        dest.write("\n")
    Path(dest.name).replace(path)


def prepare_inputs(checkpoint, adaptation, data):
    source = data / "train.jsonl"
    if file_digest(source) != adaptation["train_dataset_sha256"]:
        raise ValueError("Adaptation training corpus differs from the current Work training corpus")
    excluded = {r["id"] for r in adaptation["training_records"]}
    rows = [(json.loads(line)["id"], line) for line in source.read_text().splitlines()]
    available = [(ident, line) for ident, line in rows if ident not in excluded]
    pool = ASSETS / f"{checkpoint.name}-recovery-input.jsonl"
    contents = "".join(line+"\n" for _, line in available).encode()
    if pool.exists():
        if pool.read_bytes() != contents:
            raise ValueError(f"Existing recovery training pool has different content: {pool}")
    else:
        with pool.open("xb") as dest:
            dest.write(contents)
    ids = stable_order((ident for ident, _ in available), "mac-single-proj-qat/train/263")[:128]
    if len(set(ids)) != 128 or len(excluded) != len(adaptation["training_records"]):
        raise ValueError("Invalid adaptation or recovery training IDs")
    return pool, ids


def fit(checkpoint, pool, ontology, destination):
    subprocess.run([sys.executable, "-u", "-m", "quantstudy.training.mlx_qat",
                    "--checkpoint", str(checkpoint), "--train", str(pool), "--ontology", str(ontology),
                    "--output-dir", str(destination), "--examples", "128", "--steps", "128", "--seed", "263",
                    "--lr", "0.0001"], check=True)


def checked_fit(folder, identifiers, source_inputs, historical=False):
    log = json.loads((folder / "training.json").read_text())
    if not historical and "source_checkpoint_files_sha256" not in log:
        raise ValueError(f"Recovery has no fit-time checkpoint digest in {folder}. "
                         "Use --replay-to DIR to verify this historical fit independently.")
    # Older fit logs identify the pool and checkpoint directory. Only an independent
    # new fit with the same packed tensors can establish their weight provenance.
    if historical and "source_checkpoint_files_sha256" not in log:
        source_inputs = {k: source_inputs[k] for k in ("checkpoint_directory", "training_file_sha256")}
    expected = {**source_inputs, "seed": 263, "lr": 0.0001, "clip_grad_norm": 1.0}
    for key, value in expected.items():
        if log.get(key) != value:
            raise ValueError(f"Recovery has a different {key} in {folder}")
    if [row["id"] for row in log["training_records_in_order"]] != identifiers:
        raise ValueError(f"Recovery did not use the expected 128 training examples in order: {folder}")
    if sorted(a["arm"] for a in log["arms"]) != ["control", "qat"]:
        raise ValueError(f"Expected one QAT and one ordinary-recovery arm in {folder}")
    for arm in log["arms"]:
        name = arm["arm"]
        path = folder / f"{name}.safetensors"
        if arm["steps"] != 128 or arm["overlay"] != path.name or arm["overlay_sha256"] != file_digest(path):
            raise ValueError(f"Recovery recipe or saved tensor file differs for {path}")
    return log


def packed_tensors(path):
    tensors = dict(deserialize(path.read_bytes()))
    if set(tensors) != {"weight", "scales", "biases"}:
        raise ValueError(f"Unexpected packed projection fields in {path}")
    return {name: {"dtype": value["dtype"], "shape": value["shape"],
                   "data_sha256": hashlib.sha256(value["data"]).hexdigest()}
            for name, value in sorted(tensors.items())}


def compare_fits(original, replay, original_log, replay_log):
    for key in ("method", "optimizer", "training_records_in_order", "student_nonpadding_task_tokens_per_arm",
                "supervised_answer_tokens_per_arm", "initial_qat_vs_packed_projection_max_abs_error"):
        if original_log[key] != replay_log[key]:
            raise ValueError(f"Replay differs from the original fit in {key}")
    matched = {}
    for arm in ("control", "qat"):
        old = original / f"{arm}.safetensors"
        new = replay / old.name
        expected = packed_tensors(old)
        observed = packed_tensors(new)
        if expected != observed:
            differing = [name for name in expected if expected[name] != observed[name]]
            raise ValueError(f"Independent {arm} replay did not reproduce packed tensors: {differing}")
        matched[arm] = {"original_file_sha256": file_digest(old), "replay_file_sha256": file_digest(new),
                        "matched_tensors": observed}
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strong", action="store_true", help="Use the reference trained on 6,144 examples")
    args_mode = parser.add_mutually_exclusive_group()
    args_mode.add_argument("--replay-to", type=Path, metavar="NEW_DIR",
                           help="Fit both arms afresh in a new scratch directory, then verify the original overlays")
    args_mode.add_argument("--check-replay", type=Path, metavar="DIR",
                           help="Independently check an existing replay using only the CPU")
    args = parser.parse_args()
    checkpoint, destination = (STRONG, STRONG_RECOVERY) if args.strong else (FUSED, RECOVERY)
    replay = args.replay_to or args.check_replay
    if replay and (replay.resolve() == destination.resolve() or (args.replay_to and replay.exists())):
        parser.error("A replay must use a separate directory; --replay-to requires a new path")
    base_record = RESULTS / f"{checkpoint.name}-training.json"
    record = json.loads(base_record.read_text())
    hashes = checkpoint_files(checkpoint)
    weights = {name: digest for name, digest in hashes.items() if name.endswith(".safetensors")}
    if weights != record["model_sha256"]:
        raise ValueError("Current dense weights differ from the adaptation manifest")
    data = ASSETS / "massive/work"
    pool, ids = prepare_inputs(checkpoint, record, data)
    ontology = data / "ontology.json"
    inputs = {"checkpoint_directory": checkpoint.name, "source_checkpoint_files_sha256": hashes,
              "source_tokenizer_files_sha256": tokenizer_files(checkpoint),
              "training_file_sha256": file_digest(pool), "ontology_sha256": file_digest(ontology)}
    stem = "strong-w4" if args.strong else "adapted-w4"
    if replay:
        original_log = checked_fit(destination, ids, inputs, historical=True)
        if args.replay_to:
            fit(checkpoint, pool, ontology, replay)
        replay_log = checked_fit(replay, ids, inputs)
        matched = compare_fits(destination, replay, original_log, replay_log)
        evidence = {**inputs, "adaptation_manifest_sha256": file_digest(base_record),
                    "original_training_log_sha256": file_digest(destination / "training.json"),
                    "replay_training_log_sha256": file_digest(replay / "training.json"),
                    "training_ids": ids, "steps_per_arm": 128, "matched_overlays": matched}
        report = OUT / f"{stem}-reproduction.json"
        write_json(report, evidence)
        print(f"Confirmed both packed overlays match the independent replay. Evidence: {report}")
        return
    if not (destination / "training.json").exists():
        fit(checkpoint, pool, ontology, destination)
    log = checked_fit(destination, ids, inputs)
    log["source_adapted_weight_sha256"] = {
        name: digest for name, digest in log["source_checkpoint_files_sha256"].items() if name.endswith(".safetensors")
    }
    log["excluded_bf16_training_ids"] = len(record["training_records"])
    write_json(OUT / f"{stem}-training.json", log)


if __name__ == "__main__":
    main()
