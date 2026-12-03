"""Check train-derived group calibration and model binding with a miniature CPU Qwen3."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.qwen3 import Model, ModelArgs

from adapted_benchmark import AdaptedBackend, DenseBackend, MASK_SCHEMA, SELECTED_MODE, checkpoint_files, file_digest
from benchmark import DATA, raw_jsonl
from calibrate_mlx_groups import sorted_groups, sublayer_energies
from mlx_backend import quantize_projections


def fixture(backend, _checkpoint, precision, overlay=None):
    mx.random.seed(5)
    backend.model = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=28,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
        max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6,
    ))
    backend.model.set_dtype(mx.bfloat16)
    if precision == "int4":
        quantize_projections(backend.model, "int4")


def main():
    mx.set_default_device(mx.cpu)
    with patch.object(DenseBackend, "__init__", fixture), tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base/"config.json").write_text(json.dumps({"num_hidden_layers": 28}))
        dense = AdaptedBackend(base, "bf16").model
        packed = AdaptedBackend(base, "w4").model
        dense.save_weights(str(base/"model.safetensors"))
        rates = sorted_groups(sublayer_energies(dense, packed, [1, 4, 6, 44, 48], 2))
        assert len(rates) == 56 and rates[0]["relative_squared_error"] > rates[-1]["relative_squared_error"] > 0
        groups = [r["group"] for r in rates[:8]]
        ids = [r["id"] for r in raw_jsonl(DATA/"train.jsonl")[:16]]
        report = {"schema": MASK_SCHEMA, "rankings": rates, "checkpoint_files_sha256": checkpoint_files(base),
                  "training_file_sha256": file_digest(DATA/"train.jsonl"), "keep_groups": groups, "training_ids": ids}
        mask = base/"mixed.json"
        mask.write_text(json.dumps(report))
        with patch("adapted_benchmark.MIXED_MASK", mask):
            final = AdaptedBackend(base, SELECTED_MODE)
            eight = sum(4 if name.endswith(".self_attn") else 3 for name in groups)
            assert final.packed_bit_counts == {"4": 196-eight, "8": eight}
            assert final.precision_mask_sha256 == file_digest(mask)
            report["checkpoint_files_sha256"] = {}
            mask.write_text(json.dumps(report))
            try:
                AdaptedBackend(base, SELECTED_MODE)
            except ValueError as exc:
                assert "match" in str(exc)
            else:
                raise AssertionError("Wrong checkpoint must be rejected")
            print(f"Validated all 56 groups, packed counts {final.packed_bit_counts} and model-hash binding on CPU.")


if __name__=="__main__":
    main()
