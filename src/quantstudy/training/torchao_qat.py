"""Train one Qwen3 MLP projection with torchao fake quantization and a packed MPS forward.

Each arm starts with the same BF16 projection and sees the same answer-token
cross entropy on a frozen INT4 backbone. Only the QAT arm uses quantization in
its training forward. Both artifacts contain only packed INT4 and group buffers.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torchao.quantization import quantize_
from torchao.quantization.qat.fake_quantizer import FakeQuantizer
from torchao.quantization.qat.linear import Int4WeightOnlyQATQuantizer
from transformers import AutoTokenizer

from quantstudy.backends.torchao import (
    Backend,
    int4_config,
    projection_buffers,
    projection_digest,
)
from quantstudy.workload import messages_for, stable_order, target_answer


@torch.no_grad()
def pack(weight):
    """Build the same packed MPS layer that the regular PTQ runner constructs."""
    out_features, in_features = weight.shape
    layer = nn.Linear(in_features, out_features, bias=False, device="meta")
    layer.weight = nn.Parameter(weight.detach().to(torch.bfloat16), requires_grad=False)
    parent = nn.Sequential(layer)
    quantize_(parent, int4_config())
    return parent[0]


def read_initial_weight(checkpoint, index):
    name = f"model.layers.{index}.mlp.down_proj.weight"
    index_file = checkpoint / "model.safetensors.index.json"
    shard = json.loads(index_file.read_text())["weight_map"][name] if index_file.exists() else "model.safetensors"
    with safe_open(str(checkpoint / shard), framework="pt", device="cpu") as handle:
        return handle.get_tensor(name).detach().to(device="mps", dtype=torch.bfloat16)


@torch.no_grad()
def answer_features(model, tokens, prompt_length):
    """Capture the frozen last MLP inputs and its residual at answer-prediction positions."""
    features = {}

    def capture(key):
        def hook(_module, args):
            features[key] = args[0][:, prompt_length - 1:, :].clone()
        return hook

    block = model.model.layers[-1]
    hooks = [block.post_attention_layernorm.register_forward_pre_hook(capture("residual")),
             block.mlp.down_proj.register_forward_pre_hook(capture("x"))]
    try:
        model.model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return features["x"], features["residual"]


def get_samples(model, tokenizer, train_file, ontology, count, seed):
    rows = [json.loads(line) for line in train_file.read_text().splitlines() if line]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or count > len(by_id):
        raise ValueError("Training sample request exceeds available unique IDs or IDs repeat")
    samples, ledger = [], []
    for sample_id in stable_order(by_id, f"mac-single-proj-qat/train/{seed}")[:count]:
        row = by_id[sample_id]
        chat = tokenizer.apply_chat_template(messages_for(row["text"], ontology), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer.encode(chat, add_special_tokens=False)
        answer = tokenizer.encode(target_answer(row), add_special_tokens=False) + [tokenizer.eos_token_id]
        tokens = torch.tensor([prompt + answer[:-1]], dtype=torch.long, device="mps")
        features, residual = answer_features(model, tokens, len(prompt))
        samples.append((features, residual, torch.tensor(answer, dtype=torch.long, device="mps")))
        ledger.append(dict(id=sample_id, prompt_tokens=len(prompt), answer_tokens=len(answer)))
    torch.mps.synchronize()
    return samples, ledger


def fake_quantizer():
    recipe = Int4WeightOnlyQATQuantizer(groupsize=128, inner_k_tiles=8)
    return FakeQuantizer(recipe.get_weight_fake_quantize_config()).to("mps")


def differentiable_projection(x, weight, arm, fq):
    bf16 = weight.to(torch.bfloat16)
    if arm == "control":
        return F.linear(x, bf16)
    # torchao's official fake quantizer supplies the STE and clipping behavior.
    # The deployed Metal kernel determines the forward numeric result exactly.
    fake_output = F.linear(x, fq(bf16))
    with torch.no_grad():
        deployed = pack(bf16)(x)
    return deployed + (fake_output - fake_output.detach())


def train_arm(model, start, samples, arm, args, base_digest):
    master = nn.Parameter(start.float())
    optimizer = torch.optim.AdamW([master], lr=args.lr, weight_decay=0, foreach=False)
    fq = fake_quantizer()
    start_time = time.perf_counter()
    losses, norms = [], []
    for i in range(args.steps):
        x, residual, targets = samples[i % len(samples)]
        optimizer.zero_grad(set_to_none=True)
        projected = differentiable_projection(x, master, arm, fq)
        hidden = model.model.norm(residual + projected)
        logits = model.lm_head(hidden).float()
        loss = F.cross_entropy(logits[0], targets)
        loss.backward()
        norm = nn.utils.clip_grad_norm_([master], args.clip, foreach=False)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError("Invalid loss or gradient norm")
        optimizer.step()
        losses.append(loss.item())
        norms.append(norm.item())
        print(f"{arm} step {i + 1}/{args.steps}, answer CE {losses[-1]:.4f}", flush=True)
    packed = pack(master)
    revised = projection_buffers(packed)
    initial = projection_buffers(model.model.layers[-1].mlp.down_proj)
    path = args.output_dir / f"{arm}.safetensors"
    save_file({k: v.detach().contiguous().cpu() for k, v in revised.items()}, str(path),
              metadata={"base_projection_sha256": base_digest, "layout": "torchao-tiled-MPS-g128",
                        "projection": "last.mlp.down_proj"})
    return dict(arm=arm, answer_cross_entropy_before_each_update=losses, unclipped_gradient_l2_norm=norms,
                trainable_parameters=master.numel(), overlay=path.name,
                overlay_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                fraction_packed_words_changed=(revised["packed_weight"] != initial["packed_weight"]).float().mean().item(),
                fraction_group_parameters_changed=(revised["scale_and_zero"] != initial["scale_and_zero"]).float().mean().item(),
                train_and_export_seconds=time.perf_counter() - start_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--ontology", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--arm", choices=["both", "qat", "control"], default="both")
    args = parser.parse_args()
    if not 1 <= args.examples <= args.steps or args.lr <= 0 or args.clip <= 0:
        parser.error("Require 1 <= examples <= steps, positive LR and positive clipping threshold")
    arms = ["control", "qat"] if args.arm == "both" else [args.arm]
    args.output_dir.mkdir(exist_ok=True, parents=True)
    log = args.output_dir / "training.json"
    if any(p.exists() for p in [log] + [args.output_dir / f"{a}.safetensors" for a in arms]):
        parser.error("Select a new training output directory")
    torch.manual_seed(args.seed)
    backend = Backend(str(args.checkpoint), "int4")
    model = backend.model
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    start = read_initial_weight(args.checkpoint, model.config.num_hidden_layers - 1)
    native_last = model.model.layers[-1].mlp.down_proj
    digest = projection_digest(native_last)
    if digest != projection_digest(pack(start)):
        raise RuntimeError("Repacking the initial BF16 projection failed to reconstruct the native PTQ weights")
    samples, ledger = get_samples(model, tokenizer, args.train, json.loads(args.ontology.read_text()),
                                  args.examples, args.seed)
    with torch.no_grad():
        x = samples[0][0]
        native = native_last(x)
        raw_fake = F.linear(x, fake_quantizer()(start))
        corrected = differentiable_projection(x, start, "qat", fake_quantizer())
        if not torch.equal(corrected, native):
            raise ValueError("Initial QAT and packed PTQ projection outputs disagree")
        raw_error = (raw_fake.float() - native.float()).abs().max().item()
    logs = [train_arm(model, start, samples, arm, args, digest) for arm in arms]
    used = [ledger[i % len(ledger)] for i in range(args.steps)]
    report = dict(backend="torchao/MPS", method="Official affine INT4 FakeQuantizer STE with exact native packed forward",
                  control="BF16 final down projection trained on the same frozen INT4 activations, then packed",
                  init_packed_vs_qat_max_abs_error=0.0, init_uncorrected_fake_vs_packed_max_abs_error=raw_error,
                  base_projection_sha256=digest, lr=args.lr, clip=args.clip, steps=args.steps, seed=args.seed,
                  source_file_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
                  student_nonpadding_task_tokens_per_arm=sum(r["prompt_tokens"] + r["answer_tokens"] for r in used),
                  supervised_answer_tokens_per_arm=sum(r["answer_tokens"] for r in used),
                  examples=ledger, arms=logs)
    log.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {log}", flush=True)


if __name__ == "__main__":
    main()
