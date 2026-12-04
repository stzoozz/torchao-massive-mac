"""Check scalar and batched last-position projection against the full Qwen3 head."""

from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from quantstudy.backends.mlx_precision import AdaptedBackend
from quantstudy.evaluation.batch import generate_batch
from tests.mlx_fixtures import CPUModelTestCase, decoder_variants


def full_head_decode(model, prompt, stops, limit):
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


class BatchQualityTests(CPUModelTestCase):
    def test_last_position_head_matches_full_head(self):
        prompts = [[1, 4, 7, 8, 5], [17], [1, 4, 7, 6], [3, 11]]
        for mode, model in decoder_variants():
            with self.subTest(mode=mode):
                scalar = [full_head_decode(model, p, set(), 8) for p in prompts]
                self.assertGreater(len({tokens[0] for tokens in scalar}), 1)
                stops = {scalar[1][0]}
                expected = [full_head_decode(model, p, stops, 8) for p in prompts]
                self.assertEqual(min(map(len, expected)), 1)
                self.assertGreater(max(map(len, expected)), 1)

                backend = AdaptedBackend.__new__(AdaptedBackend)
                backend.model = model
                head_type = type(model.model.embed_tokens)
                project = head_type.as_linear
                positions = []

                def measure_projection(head, hidden):
                    positions.append(hidden.shape[1])
                    return project(head, hidden)

                with patch.object(head_type, "as_linear", measure_projection):
                    self.assertEqual([backend.generate(p, 8, set()) for p in prompts], scalar)
                    self.assertEqual([backend.generate(p, 8, stops) for p in prompts], expected)
                    self.assertEqual(backend.generate(prompts[0], 0, stops), [])
                    self.assertEqual(generate_batch(model, prompts, set(), 8), scalar)
                    self.assertEqual(generate_batch(model, prompts, stops, 8), expected)
                    self.assertEqual(generate_batch(model, prompts[:1], stops, 1), [expected[0][:1]])
                self.assertEqual(set(positions), {1})
