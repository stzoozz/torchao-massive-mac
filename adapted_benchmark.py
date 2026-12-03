"""Evaluate dense and packed MLX deployments from a single adapted Qwen3 checkpoint."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache

from benchmark import DATA, ROOT, Prompt, raw_jsonl
from checkpoint_provenance import checkpoint_files, file_digest
from mlx_backend import Backend as DenseBackend
from request_timing import measure_requests
from workload import PRECISION_INFERENCE_PATH, stable_order

TIED_EMBEDDING_MODES = {"w4-emb8": 8, "w4-emb4": 4}
SELECTED_MODE = "w4-selected-w8"
MIXED_MASK = ROOT / "results/precision-study/strong-mixed-mask.json"
MASK_SCHEMA = "mlx-w4-sublayer-relative-error-v1"
MODES = ("bf16", "w8", "w6", "w4", "w4-mlp-w8-attn", *TIED_EMBEDDING_MODES, SELECTED_MODE)
GROUP_SIZE = 128


def last_logits(model, ids, cache):
    """Project the last hidden state only, including during multi-token prefill."""
    hidden = model.model(ids, cache=cache)[:, -1:, :]
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    return head(hidden)[:, 0, :]


def decoder_bits(name, mode, high_precision=()):
    if mode == SELECTED_MODE:
        return 8 if name.rsplit(".",1)[0] in high_precision else 4
    if mode in TIED_EMBEDDING_MODES:
        return 4
    if mode == "w4-mlp-w8-attn":
        return 4 if ".mlp." in name else 8
    return int(mode[1:])


class AdaptedBackend(DenseBackend):
    """Retain the original greedy decoder and physically pack the selected linears."""

    def __init__(self, checkpoint, mode, overlay=None):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}")
        if overlay and mode != "w4":
            raise ValueError("Recovery overlays require the matching W4 backbone")
        high_precision = set()
        if mode == SELECTED_MODE:
            self.precision_mask_sha256, high_precision = load_mixed_mask(Path(checkpoint))
        if mode in TIED_EMBEDDING_MODES:
            super().__init__(str(checkpoint), "int4")
            if not self.model.args.tie_word_embeddings or hasattr(self.model, "lm_head"):
                raise ValueError("Expected Qwen3 to share one embedding between lookup and logits")
            embedding = nn.QuantizedEmbedding.from_embedding(
                self.model.model.embed_tokens, group_size=GROUP_SIZE,
                bits=TIED_EMBEDDING_MODES[mode], mode="affine",
            )
            self.model.model.embed_tokens = embedding
            mx.eval(embedding.parameters())
            mx.synchronize()
            mx.clear_cache()
            self.embedding_bits = embedding.bits
            self.embedding_weight_bytes = sum(v.nbytes for _, v in tree_flatten(embedding.parameters()))
        elif mode in ("bf16", "w4"):
            super().__init__(str(checkpoint), "bf16" if mode == "bf16" else "int4", overlay)
        else:
            super().__init__(str(checkpoint), "bf16")
            def recipe(name, module):
                if not isinstance(module, nn.Linear) or not name.startswith("model.layers."):
                    return False
                return {"bits": decoder_bits(name, mode, high_precision), "group_size": GROUP_SIZE, "mode": "affine"}

            nn.quantize(self.model, class_predicate=recipe)
            mx.eval(self.model.parameters())
            mx.synchronize()
            mx.clear_cache()

        packed = {name: layer for name, layer in self.model.named_modules()
                  if isinstance(layer, nn.QuantizedLinear)}
        num_blocks = len(self.model.model.layers)
        if len(packed) != (0 if mode == "bf16" else 7 * num_blocks):
            raise ValueError("Unexpected number of packed decoder projections")
        if any(layer.bits != decoder_bits(name, mode, high_precision) or layer.group_size != GROUP_SIZE
               for name, layer in packed.items()):
            raise ValueError("Packed precision differs from the requested recipe")
        self.quantized_layers = list(packed)
        self.packed_bit_counts = dict(Counter(str(layer.bits) for layer in packed.values()))
        self.weight_bytes = sum(v.nbytes for _, v in tree_flatten(self.model.parameters()))

    def generate(self, input_ids, max_new_tokens, eos_ids):
        if not input_ids or max_new_tokens < 0:
            raise ValueError("Provide a nonempty prompt and a nonnegative output limit")
        ids = mx.array([input_ids], dtype=mx.int32)
        cache = make_prompt_cache(self.model)
        generated = []
        for _ in range(max_new_tokens):
            ids = mx.argmax(last_logits(self.model, ids, cache), axis=-1)[:, None]
            token = ids.item()
            generated.append(token)
            if token in eos_ids:
                break
        return generated


def load_mixed_mask(checkpoint):
    contents = MIXED_MASK.read_bytes()
    mask = json.loads(contents)
    if mask["schema"] != MASK_SCHEMA or mask["checkpoint_files_sha256"] != checkpoint_files(checkpoint):
        raise ValueError("Mixed-precision mask does not match the selected weights or schema")
    layers = json.loads((checkpoint / "config.json").read_text())["num_hidden_layers"]
    expected = {f"model.layers.{i}.{g}" for i in range(layers) for g in ("self_attn", "mlp")}
    rankings = mask["rankings"]
    groups = [row["group"] for row in rankings]
    scores = [row["relative_squared_error"] for row in rankings]
    training_path = DATA / "train.jsonl"
    used_ids = set(mask["training_ids"])
    training_ids = {row["id"] for row in raw_jsonl(training_path)}
    if (layers != 28 or len(groups) != 56 or set(groups) != expected
            or any(not math.isfinite(s) or s < 0 for s in scores)
            or sorted(rankings, key=lambda r: (-r["relative_squared_error"], r["group"])) != rankings
            or groups[:8] != mask["keep_groups"] or len(used_ids) != 16 or not used_ids <= training_ids
            or len(mask["training_ids"]) != 16 or mask["training_file_sha256"] != file_digest(training_path)):
        raise ValueError("Invalid group ranking or calibration sample provenance")
    return hashlib.sha256(contents).hexdigest(), set(groups[:8])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Tokenizer and generation-config directory (defaults to checkpoint)")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seed", default="local-m4/work-dev/v1", help="Stable sample-order namespace")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--overlay", type=Path, help="Packed final projection learned from this W4 base")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.overlay and args.mode != "w4":
        parser.error("--overlay requires --mode w4")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    data_file = args.data / f"{args.split}.jsonl"
    records = raw_jsonl(data_file)
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records):
        raise ValueError("Duplicate evaluation IDs")
    ordered = stable_order(rows, args.seed)
    if min(args.offset, args.warmup) < 0 or args.count < 1 or args.offset + args.count + args.warmup > len(ordered):
        parser.error("Evaluation panel and warmup must fit disjointly in the selected split")
    panel = ordered[args.offset:args.offset + args.count]
    warm = ordered[len(ordered) - args.warmup:]
    tokenizer_dir = args.tokenizer or args.checkpoint
    prompt = Prompt(tokenizer_dir, json.loads((args.data / "ontology.json").read_text()))
    stop = json.loads((tokenizer_dir / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = {stop} if isinstance(stop, int) else set(stop)

    artifact_hashes = checkpoint_files(args.checkpoint)
    start = perf_counter()
    model = AdaptedBackend(args.checkpoint, args.mode, args.overlay)
    load_s = perf_counter() - start
    print(f"Loaded {args.mode} in {load_s:.1f}s; measured weight bytes {model.weight_bytes}", flush=True)
    args.out.mkdir(parents=True)
    metadata = {
        "backend": "mlx", "inference_path": PRECISION_INFERENCE_PATH,
        "mode": args.mode, "split": args.split, "seed": args.seed, "offset": args.offset,
        "checkpoint": args.checkpoint.name, "checkpoint_files_sha256": artifact_hashes,
        "tokenizer_files_sha256": {name: file_digest(tokenizer_dir/name) for name in
                                   ("tokenizer.json", "tokenizer_config.json", "generation_config.json")},
        "data_sha256": file_digest(data_file), "ontology_sha256": file_digest(args.data/"ontology.json"),
        "overlay": args.overlay.name if args.overlay else None,
        "overlay_sha256": file_digest(args.overlay) if args.overlay else None,
        "load_s": load_s, "group_size": GROUP_SIZE if model.quantized_layers else None,
        "packed_bit_counts": model.packed_bit_counts,
    }
    if args.mode in TIED_EMBEDDING_MODES:
        metadata.update(embedding_bits=model.embedding_bits, embedding_group_size=GROUP_SIZE,
                        embedding_weight_bytes=model.embedding_weight_bytes, shared_embedding_output_head=True)
    if args.mode == SELECTED_MODE:
        metadata["precision_mask_sha256"] = model.precision_mask_sha256
    summary = measure_requests(model, prompt, eos_ids, rows, warm, panel, args.out, metadata)
    print(json.dumps({k: summary[k] for k in ("samples", "exact", "weight_bytes", "p95_ms")}), flush=True)


if __name__ == "__main__":
    main()
