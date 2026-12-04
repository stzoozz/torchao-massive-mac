"""CPU-only Qwen3 fixtures for the MLX inference and quantization tests."""

from unittest import TestCase

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import Model, ModelArgs

from quantstudy.backends.mlx import quantize_projections


class CPUModelTestCase(TestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)


def tiny_qwen(*, seed, layers):
    mx.random.seed(seed)
    model = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=layers,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
        max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6,
    ))
    model.set_dtype(mx.bfloat16)
    model.eval()
    return model


def decoder_variants():
    model = tiny_qwen(seed=41, layers=2)
    yield "BF16", model
    quantize_projections(model, "int4")
    yield "W4 decoder", model
    model.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(
        model.model.embed_tokens, group_size=128, bits=4,
    )
    yield "W4 decoder and tied head", model
