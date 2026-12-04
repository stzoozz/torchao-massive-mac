"""Evaluate dense and packed MLX deployments from a single adapted Qwen3 checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from quantstudy.backends.mlx_precision import (
    GROUP_SIZE,
    MODES,
    SELECTED_MODE,
    TIED_EMBEDDING_MODES,
    AdaptedBackend,
)
from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt
from quantstudy.evaluation.timing import measure_requests
from quantstudy.paths import DATA
from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order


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
