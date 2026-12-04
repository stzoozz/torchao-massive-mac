"""Rank dense-vs-W4 attention/MLP output error on 16 disjoint MASSIVE training utterances."""
import argparse
import json
import math
from pathlib import Path

import mlx.core as mx

from quantstudy.backends.mlx import Backend
from quantstudy.backends.mlx_precision import MASK_SCHEMA, MIXED_MASK
from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt
from quantstudy.paths import DATA, RESULTS
from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.studies.design import STRONG
from quantstudy.workload import stable_order, target_answer


def energies(candidate, reference):
    reference = reference.astype(mx.float32)
    delta = candidate.astype(mx.float32) - reference
    return mx.stack((mx.sum(delta*delta), mx.sum(reference*reference)))


def sublayer_energies(dense, packed, token_ids, answer_start):
    """Both sublayers receive identical inputs from the packed model's trajectory."""
    if not 0 <= answer_start < len(token_ids):
        raise ValueError("Invalid first answer prediction index")
    hidden = packed.model.embed_tokens(mx.array([token_ids]))
    values = []
    for bf, w4 in zip(dense.layers, packed.layers):
        attention_input = w4.input_layernorm(hidden)
        w4_attention = w4.self_attn(attention_input, "causal", None)
        bf_attention = bf.self_attn(attention_input, "causal", None)
        values.append(energies(w4_attention[:, answer_start:], bf_attention[:, answer_start:]))
        hidden = hidden + w4_attention
        mlp_input = w4.post_attention_layernorm(hidden)
        w4_mlp = w4.mlp(mlp_input)
        # The MLP has no interaction across token positions.
        values.append(energies(w4_mlp[:, answer_start:], bf.mlp(mlp_input[:, answer_start:])))
        hidden = hidden + w4_mlp
    return mx.stack(values)


def sorted_groups(totals):
    scores = []
    for i, (difference, reference) in enumerate(totals.tolist()):
        if not (math.isfinite(difference) and math.isfinite(reference) and difference >= 0 and reference > 0):
            raise ValueError("Invalid sublayer energies")
        group = "self_attn" if i%2==0 else "mlp"
        scores.append({"group": f"model.layers.{i//2}.{group}", "relative_squared_error": difference/reference,
                       "squared_error": difference, "reference_energy": reference})
    return sorted(scores, key=lambda r: (-r["relative_squared_error"], r["group"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=STRONG)
    parser.add_argument("--out", type=Path, default=MIXED_MASK)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    bf_record = RESULTS / f"{args.checkpoint.name}-training.json"
    recovery_record = RESULTS / "precision-study/strong-w4-training.json"
    adapted = json.loads(bf_record.read_text())
    recovered = json.loads(recovery_record.read_text())
    hashes = checkpoint_files(args.checkpoint)
    weights = {name: digest for name,digest in hashes.items() if name.endswith(".safetensors")}
    if weights != adapted["model_sha256"] or weights != recovered["source_adapted_weight_sha256"]:
        raise ValueError("Both training ledgers must match the strong checkpoint")
    excluded = {r["id"] for r in adapted["training_records"]} | {r["id"] for r in recovered["training_records_in_order"]}
    train_path = DATA / "train.jsonl"
    rows = {r["id"]:r for r in raw_jsonl(train_path)}
    ids = stable_order(set(rows)-excluded, "mlx-massive-strong-group-calibration/v1")[:16]
    if len(ids)!=16:
        raise ValueError("Need sixteen unused training IDs")
    prompt = Prompt(args.checkpoint, json.loads((DATA/"ontology.json").read_text()))
    eos = json.loads((args.checkpoint/"config.json").read_text())["eos_token_id"]
    dense = Backend(args.checkpoint, "bf16").model
    packed = Backend(args.checkpoint, "int4").model
    if len(dense.layers)!=28 or len(packed.layers)!=28:
        raise ValueError("Expected 28 Qwen3 blocks")
    observations, answer_positions = [], []
    for ident in ids:
        row = rows[ident]
        prefix = prompt.encode(row["text"])
        answer = prompt.tokenizer.encode(target_answer(row), add_special_tokens=False).ids + [eos]
        data = sublayer_energies(dense, packed, prefix+answer[:-1], len(prefix)-1)
        mx.eval(data)
        observations.append(data)
        answer_positions.append(len(answer))
        print(f"Calibrated {len(observations)}/{len(ids)}", flush=True)
    ranks = sorted_groups(mx.sum(mx.stack(observations), axis=0))
    report = {"schema": MASK_SCHEMA, "checkpoint": args.checkpoint.name, "checkpoint_files_sha256": hashes,
              "training_file_sha256": file_digest(train_path), "training_ids": ids,
              "excluded_training_ledgers_sha256": {p.name:file_digest(p) for p in (bf_record,recovery_record)},
              "distinct_excluded_ids": len(excluded),
              "answer_prediction_positions": sum(answer_positions),
              "method": "Ratio of summed squared dense–W4 sublayer output differences to summed squared dense output. "
                        "Both use identical packed-trajectory inputs; all teacher-forced answer prediction positions.",
              "keep_groups": [r["group"] for r in ranks[:8]], "rankings": ranks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"Saved {args.out} with {sum(answer_positions)} answer positions", flush=True)


if __name__ == "__main__":
    main()
