"""Exercise both packed, tied embedding recipes on a 28-block CPU Qwen3 fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from quantstudy.backends.mlx import quantize_projections
from quantstudy.backends.mlx_precision import (
    TIED_EMBEDDING_MODES,
    AdaptedBackend,
    DenseBackend,
)
from tests.mlx_fixtures import CPUModelTestCase, tiny_qwen


def load_fixture(backend, _checkpoint, mode):
    if mode != "int4":
        raise ValueError("Expected an INT4 decoder")
    backend.model = tiny_qwen(seed=4, layers=28)
    quantize_projections(backend.model, "int4")


class TiedEmbeddingTests(CPUModelTestCase):
    @patch.object(DenseBackend, "__init__", load_fixture)
    def test_lookup_and_output_share_packed_weights(self):
        for mode, bits in TIED_EMBEDDING_MODES.items():
            with self.subTest(mode=mode):
                backend = AdaptedBackend("fixture", mode)
                self.assertEqual(backend.packed_bit_counts, {"4": 196})
                embedding = backend.model.model.embed_tokens
                self.assertIsInstance(embedding, nn.QuantizedEmbedding)
                self.assertEqual(embedding.bits, bits)
                self.assertEqual(backend.embedding_weight_bytes, 128 * (128 * bits // 8 + 4))
                total_bytes = sum(a.nbytes for _, a in tree_flatten(backend.model.parameters()))
                self.assertEqual(backend.weight_bytes, total_bytes)

                ids = mx.array([[1, 9, 42, 17]])
                logits = backend.model(ids)
                self.assertEqual(embedding(ids).shape, (1, 4, 128))
                self.assertEqual(logits.shape, (1, 4, 128))
                self.assertTrue(mx.all(mx.isfinite(logits)).item())

                # Compare the output projection with a reference built from input lookup rows.
                table = embedding(mx.arange(128)).astype(mx.float32)
                hidden = backend.model.model(ids)
                reference = hidden.astype(mx.float32) @ table.T
                error = mx.max(mx.abs(embedding.as_linear(hidden).astype(mx.float32) - reference))
                self.assertLess(error.item(), 0.1)

                with TemporaryDirectory() as temp:
                    path = str(Path(temp) / "packed.safetensors")
                    backend.model.save_weights(path)
                    reloaded = AdaptedBackend("fixture", mode)
                    reloaded.model.load_weights(path)
                    self.assertTrue(mx.array_equal(reloaded.model(ids), logits).item())
