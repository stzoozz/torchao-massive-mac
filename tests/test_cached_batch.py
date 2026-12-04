"""Exercise static-prefix KV cache reuse across batching, early stops and precision modes."""

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from quantstudy.backends.mlx_precision import last_logits
from quantstudy.evaluation.batch import generate_batch
from quantstudy.evaluation.cached_batch import StaticPrefix
from tests.mlx_fixtures import CPUModelTestCase, decoder_variants


class CachedBatchTests(CPUModelTestCase):
    def test_static_prefix_matches_full_prefill(self):
        prefix = [1, 41, 25, 2, 71]
        suffixes = [[1, 4, 7, 8, 5], [17], [1, 4, 7, 6], [3, 11], list(range(14))]
        prompts = [prefix + suffix for suffix in suffixes]
        for mode, model in decoder_variants():
            with self.subTest(mode=mode):
                cached = StaticPrefix(model, prefix)
                width = max(map(len, prompts))
                pads = [width - len(p) for p in prompts]
                ids = mx.array([[0] * pad + prompt for pad, prompt in zip(pads, prompts)])
                dense_logits = last_logits(model, ids, [BatchKVCache(pads) for _ in model.layers])
                cached_logits = last_logits(model, *cached.batch_inputs(prompts))
                error = mx.max(mx.abs(cached_logits.astype(mx.float32) - dense_logits.astype(mx.float32)))
                self.assertLess(error.item(), 0.12)

                expected = generate_batch(model, prompts, set(), 8)
                self.assertEqual(cached.generate(prompts, set(), 8), expected)
                early_stops = {expected[0][0]}
                for order in (prompts, prompts[:-1], prompts[::-1], prompts[1:2]):
                    reference = generate_batch(model, order, early_stops, 8)
                    self.assertEqual(cached.generate(order, early_stops, 8), reference)
                lengths = list(map(len, generate_batch(model, prompts, early_stops, 8)))
                self.assertEqual(min(lengths), 1)
                self.assertGreater(max(lengths), 1)
                with self.assertRaises(ValueError):
                    cached.generate([[0, *prefix]], set(), 1)

                long_prefix = (prefix * 52)[:259]
                long_batch = [long_prefix + suffix for suffix in ([2, 3, 7], [17], [6, 1])]
                self.assertEqual(
                    StaticPrefix(model, long_prefix).generate(long_batch, set(), 3),
                    generate_batch(model, long_batch, set(), 3),
                )
