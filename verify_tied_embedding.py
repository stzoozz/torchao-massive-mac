"""Exercise both packed, tied embedding recipes on a 28-block CPU-only Qwen3 fixture."""
import tempfile
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3 import Model, ModelArgs

from adapted_benchmark import AdaptedBackend, DenseBackend, TIED_EMBEDDING_MODES
from mlx_backend import quantize_projections


def load_fixture(backend, _checkpoint, mode):
    if mode != "int4":
        raise ValueError("Expected an INT4 decoder")
    mx.random.seed(4)
    backend.model = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=28,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
        max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6,
    ))
    backend.model.set_dtype(mx.bfloat16)
    quantize_projections(backend.model, "int4")


def verify(mode, bits):
    backend = AdaptedBackend("fixture", mode)
    assert backend.packed_bit_counts == {"4": 196}
    embedding = backend.model.model.embed_tokens
    assert isinstance(embedding, nn.QuantizedEmbedding) and embedding.bits == bits
    assert backend.embedding_weight_bytes == 128 * (128 * bits // 8 + 4)
    assert backend.weight_bytes == sum(a.nbytes for _, a in tree_flatten(backend.model.parameters()))
    ids = mx.array([[1, 9, 42, 17]])
    logits = backend.model(ids)
    assert embedding(ids).shape == logits.shape == (1, 4, 128)
    assert mx.all(mx.isfinite(logits)).item()

    # Independent check that output projection reads precisely the input lookup table.
    table = embedding(mx.arange(128)).astype(mx.float32)
    hidden = backend.model.model(ids)
    reference = hidden.astype(mx.float32) @ table.T
    err = mx.max(mx.abs(embedding.as_linear(hidden).astype(mx.float32) - reference)).item()
    assert err < 0.1, err

    with tempfile.TemporaryDirectory() as temp:
        path = str(Path(temp) / "packed.safetensors")
        backend.model.save_weights(path)
        reloaded = AdaptedBackend("fixture", mode)
        reloaded.model.load_weights(path)
        assert mx.array_equal(reloaded.model(ids), logits).item()
    print(f"{mode}: {len(backend.quantized_layers)} decoder projections, "
          f"{backend.embedding_weight_bytes} embedding bytes, tied projection max error {err:.5f}")


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    with patch.object(DenseBackend, "__init__", load_fixture):
        for name, precision in TIED_EMBEDDING_MODES.items():
            verify(name, precision)
