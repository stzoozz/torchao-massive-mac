"""Check recovery provenance and packed tensors with synthetic local checkpoints."""

import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.training.recover_w4 import checked_fit, compare_fits


def write_overlay(path, *, reverse=False, changed=False):
    # A different header order changes the file digest while preserving the tensor values.
    entries = [("weight", "U32", [0, 4]), ("scales", "BF16", [4, 6]), ("biases", "BF16", [6, 8])]
    header = {
        key: {"dtype": dtype, "shape": [1], "data_offsets": offsets}
        for key, dtype, offsets in (entries[::-1] if reverse else entries)
    }
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes([int(changed)]) + bytes(7))


class RecoveryProvenanceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.checkpoint, self.original, self.replay = (root / n for n in ("base", "original", "replay"))
        for folder in (self.checkpoint, self.original, self.replay):
            folder.mkdir()
        (self.checkpoint / "model.safetensors").write_bytes(b"original source")
        (self.checkpoint / "config.json").write_text("{}")
        self.inputs = {
            "source_checkpoint_files_sha256": checkpoint_files(self.checkpoint),
            "checkpoint_directory": "base",
            "training_file_sha256": "pool",
        }
        self.ids = [str(i) for i in range(128)]
        log = {
            **self.inputs,
            "seed": 263,
            "lr": 0.0001,
            "clip_grad_norm": 1.0,
            "training_records_in_order": [{"id": i} for i in self.ids],
            "method": "fixture",
            "optimizer": "fixture",
            "supervised_answer_tokens_per_arm": 128,
            "student_nonpadding_task_tokens_per_arm": 256,
            "initial_qat_vs_packed_projection_max_abs_error": 0,
        }
        self.logs = []
        for folder in (self.original, self.replay):
            record = dict(log, arms=[])
            for arm in ("control", "qat"):
                path = folder / f"{arm}.safetensors"
                write_overlay(path, reverse=folder == self.replay)
                record["arms"].append({
                    "arm": arm, "steps": 128, "overlay": path.name, "overlay_sha256": file_digest(path),
                })
            if folder == self.original:
                del record["source_checkpoint_files_sha256"]
            (folder / "training.json").write_text(json.dumps(record))
            self.logs.append(checked_fit(folder, self.ids, self.inputs, historical=folder == self.original))

    def test_historical_log_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "no fit-time checkpoint digest"):
            checked_fit(self.original, self.ids, self.inputs)

    def test_reordered_headers_preserve_tensor_values(self):
        matched = compare_fits(self.original, self.replay, *self.logs)
        for arm in matched.values():
            self.assertNotEqual(arm["original_file_sha256"], arm["replay_file_sha256"])
            self.assertEqual(set(arm["matched_tensors"]), {"weight", "scales", "biases"})

    def test_replay_rejects_changed_source(self):
        (self.checkpoint / "model.safetensors").write_bytes(b"different source")
        changed_inputs = {**self.inputs, "source_checkpoint_files_sha256": checkpoint_files(self.checkpoint)}
        with self.assertRaisesRegex(ValueError, "source_checkpoint_files_sha256"):
            checked_fit(self.replay, self.ids, changed_inputs)

    def test_changed_overlay_fails_tensor_and_file_checks(self):
        write_overlay(self.replay / "qat.safetensors", reverse=True, changed=True)
        with self.assertRaisesRegex(ValueError, r"\['weight'\]"):
            compare_fits(self.original, self.replay, *self.logs)
        with self.assertRaisesRegex(ValueError, "saved tensor file differs"):
            checked_fit(self.replay, self.ids, self.inputs)
