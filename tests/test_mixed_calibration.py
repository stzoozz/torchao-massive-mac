"""Check group calibration and mask provenance with a miniature CPU Qwen3."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from quantstudy.backends import mlx_precision
from quantstudy.backends.mlx import quantize_projections
from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.quantization.mlx_calibration import sorted_groups, sublayer_energies
from tests.mlx_fixtures import CPUModelTestCase, tiny_qwen


def load_fixture(backend, _checkpoint, precision, overlay=None):
    backend.model = tiny_qwen(seed=5, layers=28)
    if precision == "int4":
        quantize_projections(backend.model, "int4")


class MixedCalibrationTests(CPUModelTestCase):
    @patch.object(mlx_precision.DenseBackend, "__init__", load_fixture)
    def test_selected_groups_and_checkpoint_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"num_hidden_layers": 28}))
            dense = mlx_precision.AdaptedBackend(root, "bf16").model
            packed = mlx_precision.AdaptedBackend(root, "w4").model
            dense.save_weights(str(root / "model.safetensors"))

            rankings = sorted_groups(sublayer_energies(dense, packed, [1, 4, 6, 44, 48], 2))
            self.assertEqual(len(rankings), 56)
            scores = [r["relative_squared_error"] for r in rankings]
            self.assertGreater(scores[0], scores[-1])
            self.assertGreater(scores[-1], 0)
            groups = [r["group"] for r in rankings[:8]]

            training_ids = [f"fixture-{i}" for i in range(16)]
            training_path = root / "train.jsonl"
            training_path.write_text("".join(json.dumps({"id": i}) + "\n" for i in training_ids))
            report = {
                "schema": mlx_precision.MASK_SCHEMA,
                "rankings": rankings,
                "checkpoint_files_sha256": checkpoint_files(root),
                "training_file_sha256": file_digest(training_path),
                "keep_groups": groups,
                "training_ids": training_ids,
            }
            mask = root / "mixed.json"
            mask.write_text(json.dumps(report))
            with patch.object(mlx_precision, "MIXED_MASK", mask), patch.object(mlx_precision, "DATA", root):
                final = mlx_precision.AdaptedBackend(root, mlx_precision.SELECTED_MODE)
                eight_bit = sum(4 if name.endswith(".self_attn") else 3 for name in groups)
                self.assertEqual(final.packed_bit_counts, {"4": 196 - eight_bit, "8": eight_bit})
                self.assertEqual(final.precision_mask_sha256, file_digest(mask))

                report["checkpoint_files_sha256"] = {}
                mask.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "match"):
                    mlx_precision.AdaptedBackend(root, mlx_precision.SELECTED_MODE)
