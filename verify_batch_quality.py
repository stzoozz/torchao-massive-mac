"""Check left-padded batching, true positions and EOS against ordinary scalar Qwen3 on CPU."""
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs
from batch_quality import generate_batch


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


def main():
    mx.set_default_device(mx.cpu)
    mx.random.seed(41)
    m = Model(ModelArgs(
        model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
        max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6,
    ))
    m.eval()
    prompts = [[1, 4, 7, 8, 5], [17], [1, 4, 7, 6], [3, 11]]
    scalar = [serial(m, p, set(), 8) for p in prompts]
    if len({tokens[0] for tokens in scalar}) == 1:
        raise ValueError("Fixture needs distinct first predictions")
    stops = {scalar[1][0]}
    expected = [serial(m, p, stops, 8) for p in prompts]
    assert min(map(len, expected)) == 1 and max(map(len, expected)) > 1
    assert generate_batch(m, prompts, set(), 8) == scalar
    assert generate_batch(m, prompts, stops, 8) == expected
    assert generate_batch(m, prompts[:1], stops, 1) == [expected[0][:1]]
    print("Four mixed-length prompts matched all scalar greedy tokens with and without early EOS.")


if __name__ == "__main__":
    main()
