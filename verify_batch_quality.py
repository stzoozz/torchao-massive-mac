"""Check scalar and batched last-position projection against full-head Qwen3 on CPU."""
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs

from adapted_benchmark import AdaptedBackend
from batch_quality import generate_batch
from mlx_backend import quantize_projections


def serial(model, prompt, stops, limit):
    cache = make_prompt_cache(model)
    ids = mx.array([prompt])
    result = []
    for _ in range(limit):
        predicted = mx.argmax(model(ids, cache=cache)[0, -1]).item()
        result.append(predicted)
        if predicted in stops:
            break
        ids = mx.array([[predicted]])
    return result


def verify(m, mode):
    prompts = [[1, 4, 7, 8, 5], [17], [1, 4, 7, 6], [3, 11]]
    scalar = [serial(m, p, set(), 8) for p in prompts]
    if len({tokens[0] for tokens in scalar}) == 1:
        raise ValueError("Fixture needs distinct first predictions")
    stops = {scalar[1][0]}
    expected = [serial(m, p, stops, 8) for p in prompts]
    assert min(map(len, expected)) == 1 and max(map(len, expected)) > 1
    backend = AdaptedBackend.__new__(AdaptedBackend)
    backend.model = m
    head_type = type(m.model.embed_tokens)
    project = head_type.as_linear
    positions = []

    def measured_head(self, hidden):
        positions.append(hidden.shape[1])
        return project(self, hidden)

    with patch.object(head_type, "as_linear", measured_head):
        assert [backend.generate(p, 8, set()) for p in prompts] == scalar
        assert [backend.generate(p, 8, stops) for p in prompts] == expected
        assert backend.generate(prompts[0], 0, stops) == []
        assert generate_batch(m, prompts, set(), 8) == scalar
        assert generate_batch(m, prompts, stops, 8) == expected
        assert generate_batch(m, prompts[:1], stops, 1) == [expected[0][:1]]
    assert set(positions) == {1}, positions
    print(f"{mode}: four mixed-length prompts matched full-head greedy IDs and EOS; "
          f"all {len(positions)} scalar/batched head calls projected one position.")


def main():
    mx.set_default_device(mx.cpu)
    mx.random.seed(41)
    m = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
        max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6,
    ))
    m.set_dtype(mx.bfloat16)
    m.eval()
    verify(m, "BF16")
    quantize_projections(m, "int4")
    verify(m, "W4 decoder")
    m.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(m.model.embed_tokens, group_size=128, bits=4)
    verify(m, "W4 decoder and tied head")


if __name__ == "__main__":
    main()
