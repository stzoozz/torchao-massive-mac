"""Exercise recovery provenance and packed tensor checks on CPU-only synthetic files."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from checkpoint_provenance import checkpoint_files, file_digest
from recover_adapted_w4 import checked_fit, compare_fits


def overlay(path, reverse=False, changed=False):
    # Three packed arrays. Permuting JSON keys changes the file hash without changing tensor data.
    entries = [("weight", "U32", [0, 4]), ("scales", "BF16", [4, 6]), ("biases", "BF16", [6, 8])]
    header = {key: {"dtype": dtype, "shape": [1], "data_offsets": offsets}
              for key, dtype, offsets in (entries[::-1] if reverse else entries)}
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes([int(changed)]) + bytes(7))


def expect_failure(fn, message):
    try:
        fn()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"Expected failure containing {message!r}")


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint, original, replay = [root/n for n in ("base", "original", "replay")]
        for folder in (checkpoint, original, replay):
            folder.mkdir()
        (checkpoint/"model.safetensors").write_bytes(b"original source")
        (checkpoint/"config.json").write_text("{}")
        inputs = {"source_checkpoint_files_sha256": checkpoint_files(checkpoint),
                  "checkpoint_directory": "base", "training_file_sha256": "pool"}
        ids = [str(i) for i in range(128)]
        log = {**inputs, "seed": 263, "lr": 0.0001, "clip_grad_norm": 1.0,
               "training_records_in_order": [{"id": i} for i in ids], "method": "fixture",
               "optimizer": "fixture", "supervised_answer_tokens_per_arm": 128,
               "student_nonpadding_task_tokens_per_arm": 256,
               "initial_qat_vs_packed_projection_max_abs_error": 0}
        logs = []
        for folder in (original, replay):
            record = dict(log, arms=[])
            for arm in ("control", "qat"):
                path = folder/f"{arm}.safetensors"
                overlay(path, reverse=folder==replay)
                record["arms"].append({"arm": arm, "steps": 128, "overlay": path.name,
                                       "overlay_sha256": file_digest(path)})
            if folder == original:
                del record["source_checkpoint_files_sha256"]
            (folder/"training.json").write_text(json.dumps(record))
            logs.append(checked_fit(folder, ids, inputs, historical=folder==original))
        expect_failure(lambda: checked_fit(original, ids, inputs), "no fit-time checkpoint digest")
        matched = compare_fits(original, replay, *logs)
        for arm in matched.values():
            assert arm["original_file_sha256"] != arm["replay_file_sha256"]
            assert set(arm["matched_tensors"]) == {"weight", "scales", "biases"}
        (checkpoint/"model.safetensors").write_bytes(b"different source")
        changed_inputs = {**inputs, "source_checkpoint_files_sha256": checkpoint_files(checkpoint)}
        expect_failure(lambda: checked_fit(replay, ids, changed_inputs), "source_checkpoint_files_sha256")
        overlay(replay/"qat.safetensors", reverse=True, changed=True)
        expect_failure(lambda: compare_fits(original, replay, *logs), "['weight']")
        expect_failure(lambda: checked_fit(replay, ids, inputs), "saved tensor file differs")
        print("Passed CPU checks for historical records, stale sources, serialization order and changed tensor bytes.")


if __name__ == "__main__":
    main()
