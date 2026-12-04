"""Opt-in batched Qwen3 quality screen with a reusable template-only KV prefix."""
import hashlib
import json
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from quantstudy.evaluation.batch import decode_batch, main
from quantstudy.evaluation.protocol import MAX_TOKENS
from quantstudy.workload import messages_for

CACHED_PATH = "last-position-head-static-prefix-v1"


def template_prefix(prompt):
    # Stop before the utterance placeholder. Drop the last BPE token at that boundary
    # in case its tokenization changes when real text follows the template.
    marker = "PlaceholderForUserUtterance_82d69e"
    rendered = prompt.template.render(messages=messages_for(marker, prompt.ontology),
                                      enable_thinking=False, add_generation_prompt=True)
    if rendered.count(marker) != 1:
        raise ValueError("Cannot identify the user-utterance boundary in this template")
    before_user, _, _ = rendered.partition(marker)
    ids = prompt.tokenizer.encode(before_user, add_special_tokens=False).ids[:-1]
    if not ids:
        raise ValueError("The prompt template has no fixed token prefix")
    return ids


class StaticPrefix:
    def __init__(self, model, prefix):
        if not model.args.tie_word_embeddings or not prefix:
            raise ValueError("Expected a nonempty template prefix and a tied Qwen3 model")
        self.model = model
        self.prefix = tuple(prefix)
        caches = [BatchKVCache([0]) for _ in model.layers]
        model.model(mx.array([prefix], dtype=mx.int32), cache=caches)
        self.layers = [cache.keys_and_values() for cache in caches]
        mx.eval(self.layers)

    def batch_inputs(self, prompts):
        length = len(self.prefix)
        if not prompts or any(len(p) <= length or tuple(p[:length]) != self.prefix for p in prompts):
            raise ValueError("Every request must independently match the template prefix and have a suffix")
        width = max(map(len, prompts))
        pads = [width-len(p) for p in prompts]
        # Preserve the full-prefill layout exactly. The first P physical columns
        # contain leading padding followed by a variable number of prefix KV pairs.
        # Uncached prefix-tail tokens, if any, are replayed before each real suffix.
        tokens = mx.array([([0]*pad+p)[length:] for pad, p in zip(pads, prompts)], dtype=mx.int32)
        left = mx.array(pads, dtype=mx.int32)
        source = mx.maximum(mx.arange(length)[None, :] - left[:, None], 0)
        offsets = length-left
        caches = []
        for keys, values in self.layers:
            # The placeholder at negative source indices is never attended to:
            # BatchKVCache masks all physical positions before each row's left pad.
            k, v = (mx.take(t[0], source, axis=1).transpose(1, 0, 2, 3) for t in (keys, values))
            cache = BatchKVCache(pads)
            cache.state = k, v, offsets, left, length
            caches.append(cache)
        return tokens, caches

    def generate(self, prompts, eos_ids, max_tokens=MAX_TOKENS):
        if max_tokens < 1:
            raise ValueError("Provide a positive generation limit")
        tokens, caches = self.batch_inputs(prompts)
        return decode_batch(self.model, tokens, caches, eos_ids, max_tokens)


def make_cached_generator(model, prompt, eos):
    start = perf_counter()
    prefix = template_prefix(prompt)
    cache = StaticPrefix(model, prefix)
    metadata = {"inference_path": CACHED_PATH, "static_prefix_tokens": len(prefix),
                "static_prefix_token_ids_sha256": hashlib.sha256(json.dumps(prefix).encode()).hexdigest(),
                "static_prefix_build_seconds": perf_counter()-start}
    return lambda inputs: cache.generate(inputs, eos), metadata


if __name__ == "__main__":
    main(generator_factory=make_cached_generator)
