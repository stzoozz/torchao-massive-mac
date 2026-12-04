"""Rank attention/MLP groups by paired BF16 and packed INT4 projection distortion on training rows."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from quantstudy.backends.torchao import Backend
from quantstudy.workload import messages_for, stable_order, target_answer


@torch.no_grad()
def rank_groups(backbone, dense, rows, tokenizer, ontology, positions):
    """Use actual INT4 trajectory inputs in both sides of each layer-local comparison.

    Sample at most the last N teacher-forced answer-prediction positions. Summing
    squared errors and reference energies across examples gives a relative error
    for each projection. Average those ratios within each attention or MLP group.
    """
    names = backbone.quantized_layers
    paired_energies = defaultdict(list)
    first_answer = 0

    def hook(name, reference):
        def compare(layer, args, output):
            begin = max(first_answer, output.shape[1] - positions)
            x = args[0][:, begin:, :]
            native = output[:, begin:, :].float()
            ref = reference(x).float()
            paired_energies[name].append(torch.stack(((native-ref).square().sum(), ref.square().sum())))
        return compare

    handles = [backbone.model.get_submodule(name).register_forward_hook(
        hook(name, dense.model.get_submodule(name))) for name in names]
    seen_tokens = 0
    try:
        for row in rows:
            chat = tokenizer.apply_chat_template(messages_for(row["text"], ontology), tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
            prompt = tokenizer.encode(chat, add_special_tokens=False)
            answer = tokenizer.encode(target_answer(row), add_special_tokens=False) + [tokenizer.eos_token_id]
            ids = torch.tensor([prompt + answer[:-1]], dtype=torch.long, device="mps")
            first_answer = len(prompt) - 1
            seen_tokens += min(len(answer), positions)
            backbone.model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        torch.mps.synchronize()
    finally:
        for handle in handles:
            handle.remove()

    grouped = defaultdict(dict)
    for name in names:
        observations = paired_energies[name]
        if len(observations) != len(rows):
            raise ValueError(f"Unexpected invocation count for {name}")
        difference, reference = torch.stack(observations).sum(0).tolist()
        if not (reference > 0 and 0 <= difference < float("inf")):
            raise ValueError(f"Invalid layer energies for {name}")
        group, proj = name.rsplit(".", 1)
        grouped[group][proj] = difference / reference
    scores = []
    for group, errors in grouped.items():
        scores.append({"group": group, "relative_squared_error": sum(errors.values()) / len(errors),
                       "projection_relative_squared_error": errors})
    if len(scores) != 2 * backbone.model.config.num_hidden_layers:
        raise ValueError("Some decoder groups were not observed")
    scores.sort(key=lambda r: (-r["relative_squared_error"], r["group"]))
    return scores, seen_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--positions", type=int, default=8)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new sensitivity artifact path")
    rows = [json.loads(s) for s in args.train.read_text().splitlines() if s]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or not 1 <= args.examples <= len(by_id) or args.positions < 1:
        parser.error("Training rows must have distinct IDs and the panel must be nonempty")
    ids = stable_order(by_id, f"mac-projection-sensitivity/train/{args.seed}")[:args.examples]
    backbone, dense = Backend(str(args.checkpoint), "int4"), Backend(str(args.checkpoint), "bf16")
    n = dense.model.config.num_hidden_layers
    if not 1 <= args.keep < 2*n:
        parser.error("--keep must retain at least one group and quantize at least one")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    ontology = json.loads(args.ontology.read_text())
    scores, observed = rank_groups(backbone, dense, [by_id[i] for i in ids], tokenizer,
                                   ontology, args.positions)
    report = dict(schema="torchao-mps-group-sensitivity-v1", num_hidden_layers=n,
                  keep_groups=[r["group"] for r in scores[:args.keep]], rankings=scores,
                  training_file_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
                  training_ids=ids, max_answer_positions_per_example=args.positions,
                  answer_prediction_positions=observed, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print("BF16 groups:", ", ".join(report["keep_groups"]), flush=True)


if __name__ == "__main__":
    main()
