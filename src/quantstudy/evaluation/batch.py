"""Batched greedy Qwen3 semantic scoring. Wall time describes the batch run only."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache

from quantstudy.backends.mlx_precision import (
    MODES,
    SELECTED_MODE,
    AdaptedBackend,
    last_logits,
)
from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt, scored
from quantstudy.paths import DATA
from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order


def generate_batch(model, prompts, eos_ids, max_tokens=MAX_TOKENS):
    if not prompts or any(not p for p in prompts) or max_tokens < 1:
        raise ValueError("Provide nonempty prompts and a positive generation limit")
    if not model.args.tie_word_embeddings or hasattr(model, "lm_head"):
        raise ValueError("Expected a tied Qwen3 language model")

    width = max(map(len, prompts))
    pads = [width-len(p) for p in prompts]
    tokens = mx.array([[0]*pad+p for pad, p in zip(pads, prompts)], dtype=mx.int32)
    caches = [BatchKVCache(pads) for _ in model.layers]
    return decode_batch(model, tokens, caches, eos_ids, max_tokens)


def decode_batch(model, tokens, caches, eos_ids, max_tokens):
    generated = [[] for _ in range(tokens.shape[0])]
    active = list(range(tokens.shape[0]))
    for step in range(max_tokens):
        next_ids = mx.argmax(last_logits(model, tokens, caches), axis=-1)
        values = next_ids.tolist()
        survivors = []
        for local, original in enumerate(active):
            generated[original].append(values[local])
            if values[local] not in eos_ids:
                survivors.append(local)
        if not survivors or step+1 == max_tokens:
            break
        if len(survivors) < len(active):
            selectors = mx.array(survivors)
            # Do not keep adding tokens to finished requests. All cache layers
            # retain the same surviving sequence IDs and true positional offsets.
            # Keep the original left padding: compacting it would synchronize
            # to Python independently for every layer on each EOS event.
            for cache in caches:
                keys, values, offsets, left_pad, filled = cache.state
                cache.state = keys[selectors], values[selectors], offsets[selectors], left_pad[selectors], filled
            next_ids = next_ids[selectors]
            active = [active[k] for k in survivors]
        tokens = next_ids[:, None]
    return generated


def main(generator_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--seed", default="local-m4/work-dev/v1")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    if args.overlay and args.mode != "w4":
        parser.error("--overlay requires --mode w4")
    path = args.data / "validation.jsonl"
    rows = raw_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    order = stable_order(by_id, args.seed)
    if (len(by_id) != len(rows) or args.offset < 0 or min(args.count, args.batch) < 1
            or args.offset + args.count > len(order)):
        parser.error("Invalid panel or duplicate evaluation IDs")
    panel = order[args.offset:args.offset+args.count]
    tokenizer_dir = args.tokenizer or args.checkpoint
    prompt = Prompt(tokenizer_dir, json.loads((args.data/"ontology.json").read_text()))
    stops = json.loads((tokenizer_dir/"generation_config.json").read_text())["eos_token_id"]
    eos_ids = {stops} if isinstance(stops, int) else set(stops)
    hashes = checkpoint_files(args.checkpoint)
    deployed = AdaptedBackend(args.checkpoint, args.mode, args.overlay)
    args.out.mkdir(parents=True)
    observations = []
    start = perf_counter()
    if generator_factory is None:
        generate = lambda inputs: generate_batch(deployed.model, inputs, eos_ids)
        prefill_metadata = {}
    else:
        generate, prefill_metadata = generator_factory(deployed.model, prompt, eos_ids)
    with (args.out/"requests.jsonl").open("x") as sink:
        for offset in range(0, len(panel), args.batch):
            batch_ids = panel[offset:offset+args.batch]
            inputs = [prompt.encode(by_id[i]["text"]) for i in batch_ids]
            outputs = generate(inputs)
            for ident, source, generated in zip(batch_ids, inputs, outputs):
                row = by_id[ident]
                output = prompt.tokenizer.decode(generated, skip_special_tokens=True)
                exact, intent, schema = scored(row, output)
                record = dict(id=ident, text=row["text"], gold_intent=row["intent"], gold_slots=row["slots"],
                              input_tokens=len(source), output_tokens=len(generated), output=output,
                              generated_ids=generated, reached_eos=generated[-1] in eos_ids,
                              exact=exact, intent_correct=intent, schema_valid=schema)
                observations.append(record)
                sink.write(json.dumps(record, ensure_ascii=False)+"\n")
            sink.flush()
            print(f"{args.mode}: {len(observations)}/{len(panel)}", flush=True)
    seconds = perf_counter() - start
    slots = [r for r in observations if r["gold_slots"]]
    summary = {
        "measurement": "batched quality screen", "backend": "mlx", "mode": args.mode,
        "inference_path": PRECISION_INFERENCE_PATH,
        "samples": len(panel), "batch_size": args.batch, "offset": args.offset, "seed": args.seed,
        "max_new_tokens": MAX_TOKENS, "panel_sha256": hashlib.sha256("\n".join(panel).encode()).hexdigest(),
        "data_sha256": file_digest(path), "ontology_sha256": file_digest(args.data/"ontology.json"),
        "tokenizer_files_sha256": {name: file_digest(tokenizer_dir/name) for name in
                                   ("tokenizer.json", "tokenizer_config.json", "generation_config.json")},
        "checkpoint": args.checkpoint.name, "checkpoint_files_sha256": hashes,
        "overlay_sha256": file_digest(args.overlay) if args.overlay else None,
        "weight_bytes": deployed.weight_bytes, "packed_bit_counts": deployed.packed_bit_counts,
        "with_slots": len(slots), "exact_with_slots": sum(r["exact"] for r in slots),
        "eos": sum(r["reached_eos"] for r in observations),
        "wall_seconds": seconds, "requests_per_second": len(panel)/seconds,
    }
    for key in ("exact", "intent_correct", "schema_valid", "input_tokens", "output_tokens"):
        summary[key] = sum(r[key] for r in observations)
    if args.mode == SELECTED_MODE:
        summary["precision_mask_sha256"] = deployed.precision_mask_sha256
    summary.update(prefill_metadata)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({key: summary[key] for key in ("exact", "samples", "requests_per_second")}), flush=True)


if __name__ == "__main__":
    main()
