"""Check fixed-prefix KV reuse on CPU or compare two recorded Apple-GPU quality screens."""
import argparse
import json
from pathlib import Path

from workload import PRECISION_INFERENCE_PATH


def compare(original, cached):
    from benchmark import raw_jsonl
    from cached_batch_quality import CACHED_PATH

    a, b = (json.loads((folder/"summary.json").read_text()) for folder in (original, cached))
    if a["inference_path"] != PRECISION_INFERENCE_PATH or b["inference_path"] != CACHED_PATH:
        raise ValueError("Supply full-prefill and static-prefix runs, in that order")
    fields = ("mode","seed","checkpoint_files_sha256","overlay_sha256","data_sha256","ontology_sha256",
              "tokenizer_files_sha256","packed_bit_counts","batch_size","max_new_tokens","precision_mask_sha256")
    if any(a.get(k) != b.get(k) for k in fields):
        raise ValueError("Quality runs use different model, precision, data or batch settings")
    baseline, candidate = (raw_jsonl(folder/"requests.jsonl") for folder in (original, cached))
    start = b["offset"] - a["offset"]
    reference = baseline[start:start+len(candidate)]
    if (start < 0 or start % a["batch_size"] or [r["id"] for r in reference] != [r["id"] for r in candidate]
            or (len(candidate) % a["batch_size"] and start + len(candidate) != len(baseline))):
        raise ValueError("Candidate must match baseline IDs in exactly the same complete batches")
    differences = []
    same_tokens = same_score = same_eos = 0
    for x, y in zip(reference, candidate):
        if (x["text"],x["gold_intent"],x["gold_slots"]) != (y["text"],y["gold_intent"],y["gold_slots"]):
            raise ValueError(f"Gold mismatch for {x['id']}")
        tokens = x["generated_ids"] == y["generated_ids"]
        score = x["exact"] == y["exact"]
        eos = x["reached_eos"] == y["reached_eos"]
        same_tokens += tokens
        same_score += score
        same_eos += eos
        if not tokens or not score or not eos:
            differences.append({"id": x["id"], "baseline": x["output"], "cached": y["output"],
                                "baseline_exact": x["exact"], "cached_exact": y["exact"]})
    report = {"n":len(candidate), "identical_token_sequences":same_tokens, "same_strict_score":same_score,
              "same_eos":same_eos, "baseline_exact":sum(r["exact"] for r in reference),
              "cached_exact":sum(r["exact"] for r in candidate), "differences":differences,
              "cached_prefix_tokens":b["static_prefix_tokens"], "cached_requests_per_second":b["requests_per_second"]}
    if start==0 and len(baseline)==len(candidate):
        report.update(full_requests_per_second=a["requests_per_second"],
                      matched_panel_wall_speedup=a["wall_seconds"]/b["wall_seconds"])
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cpu_fixtures():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.cache import BatchKVCache
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from adapted_benchmark import last_logits
    from batch_quality import generate_batch
    from cached_batch_quality import StaticPrefix
    from mlx_backend import quantize_projections

    mx.set_default_device(mx.cpu)
    mx.random.seed(41)
    m = Model(ModelArgs(model_type="qwen3", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                       num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=128, num_key_value_heads=4,
                       max_position_embeddings=1024, head_dim=32, tie_word_embeddings=True, rope_theta=1e6))
    m.set_dtype(mx.bfloat16)
    m.eval()
    prefix = [1, 41, 25, 2, 71]
    prompts = [prefix+p for p in ([1,4,7,8,5], [17], [1,4,7,6], [3,11], list(range(14)))]
    for mode in ("BF16", "W4 decoder", "W4 decoder and head"):
        if mode=="W4 decoder":
            quantize_projections(m, "int4")
        elif mode=="W4 decoder and head":
            m.model.embed_tokens = nn.QuantizedEmbedding.from_embedding(m.model.embed_tokens, group_size=128, bits=4)
        cached = StaticPrefix(m, prefix)
        width = max(map(len,prompts))
        pads = [width-len(p) for p in prompts]
        ids = mx.array([[0]*pad+p for pad,p in zip(pads,prompts)])
        dense_logits = last_logits(m, ids, [BatchKVCache(pads) for _ in m.layers])
        cached_logits = last_logits(m, *cached.batch_inputs(prompts))
        error = mx.max(mx.abs(cached_logits.astype(mx.float32)-dense_logits.astype(mx.float32))).item()
        assert error < 0.12, (mode, error)
        expected = generate_batch(m, prompts, set(), 8)
        assert cached.generate(prompts, set(), 8) == expected
        early_stops = {expected[0][0]}
        for order in (prompts, prompts[:-1], prompts[::-1], prompts[1:2]):
            reference = generate_batch(m, order, early_stops, 8)
            assert cached.generate(order, early_stops, 8) == reference
        assert min(map(len,generate_batch(m, prompts, early_stops, 8))) == 1
        assert max(map(len,generate_batch(m, prompts, early_stops, 8))) > 1
        try:
            cached.generate([[0, *prefix]], set(), 1)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted a request with the wrong template prefix")
        long_prefix = (prefix * 52)[:259]
        long_batch = [long_prefix + suffix for suffix in ([2,3,7], [17], [6,1])]
        assert StaticPrefix(m,long_prefix).generate(long_batch,set(),3) == generate_batch(m,long_batch,set(),3)
        print(f"{mode}: full and cached token sequences match across varying padding, cache growth, EOS and repeat orders; "
              f"first-logit max abs difference {error:.5g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("FULL_DIR","CACHED_DIR"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        cpu_fixtures()
