"""Supervised one-projection INT4 recovery on a frozen, packed Qwen3 backbone.

QAT uses the same packed forward as deployment with a straight-through weight
gradient. The control trains the same projection in BF16 and packs it after
training. Both arms use identical incoming features from an INT4 backbone.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_model
from transformers import AutoTokenizer

from quantstudy.backends.mlx import quantize_projections
from quantstudy.provenance import checkpoint_files, file_digest, tokenizer_files
from quantstudy.workload import messages_for, stable_order, target_answer


def pack(weight):
    return mx.quantize(weight.astype(mx.bfloat16), group_size=128, bits=4, mode="affine")


def packed_forward(x, packed):
    weight, scales, biases = packed
    return mx.quantized_matmul(
        x, weight, scales, biases, transpose=True, group_size=128, bits=4, mode="affine"
    )


def project(x, master, arm):
    weight = master.astype(mx.bfloat16)
    dense = x @ weight.T
    if arm == "control":
        return dense
    # The subtraction is exactly zero in the forward pass. Its derivative
    # supplies the straight-through gradient for each latent BF16 weight.
    quantized = packed_forward(x, pack(mx.stop_gradient(weight)))
    return quantized + (dense - mx.stop_gradient(dense))


def answer_features(net, tokens, prompt_length):
    """Cache only the final MLP inputs at answer-prediction positions."""
    h = net.embed_tokens(tokens)
    mask = create_attention_mask(h, None)
    for block in net.layers[:-1]:
        h = block(h, mask, None)
    last = net.layers[-1]
    h = h + last.self_attn(last.input_layernorm(h), mask, None)
    h = h[:, prompt_length - 1 :, :]
    x = last.post_attention_layernorm(h)
    x = swiglu(last.mlp.gate_proj(x), last.mlp.up_proj(x))
    return mx.contiguous(x), mx.contiguous(h)


def make_examples(net, tokenizer, train, ontology, limit, seed):
    rows = [json.loads(s) for s in train.read_text().splitlines() if s.strip()]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or not 1 <= limit <= len(rows):
        raise ValueError("Invalid sample count or duplicate training IDs")
    ids = stable_order(by_id, f"mac-single-proj-qat/train/{seed}")[:limit]
    samples = []
    ledger = []
    for rid in ids:
        r = by_id[rid]
        prompt_text = tokenizer.apply_chat_template(
            messages_for(r["text"], ontology), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt = tokenizer.encode(prompt_text, add_special_tokens=False)
        answer = tokenizer.encode(target_answer(r), add_special_tokens=False)
        answer.append(tokenizer.eos_token_id)
        # Token at prompt_length-1 predicts the first gold answer token.
        x, residual = answer_features(net, mx.array([prompt + answer[:-1]]), len(prompt))
        targets = mx.array([answer])
        mx.eval(x, residual, targets)
        samples.append((x, residual, targets))
        ledger.append({"id": rid, "prompt_tokens": len(prompt), "answer_tokens": len(answer)})
    return samples, ledger


def answer_loss(net, master, sample, arm):
    x, residual, targets = sample
    hidden = net.norm(residual + project(x, master, arm))
    logits = net.embed_tokens.as_linear(hidden).astype(mx.float32)
    return nn.losses.cross_entropy(logits, targets, reduction="mean")


def pack_delta(start, end):
    first, final = pack(start), pack(end)
    # Eight unsigned 4-bit codes are stored per uint32. Count code changes
    # independently of learned scales and affine biases.
    different = mx.zeros((), mx.int32)
    for shift in range(0, 32, 4):
        a = mx.right_shift(first[0], shift) & 15
        b = mx.right_shift(final[0], shift) & 15
        different = different + mx.sum(a != b)
    return {
        "fraction_4bit_codes_changed": different.item() / start.size,
        "fraction_group_scales_changed": mx.mean(first[1] != final[1]).item(),
        "fraction_group_biases_changed": mx.mean(first[2] != final[2]).item(),
    }


def train_arm(net, start, samples, arm, steps, learning_rate, clip, output):
    master = start.astype(mx.float32)
    optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=0)
    def loss(w, x, residual, targets):
        return answer_loss(net, w, (x, residual, targets), arm)
    value_grad = mx.value_and_grad(loss)
    losses = []
    gradient_norms = []
    t0 = time.perf_counter()
    for i in range(steps):
        value, grad = value_grad(master, *samples[i % len(samples)])
        norm = mx.sqrt(mx.sum(grad * grad))
        grad = grad * mx.minimum(1.0, clip / mx.maximum(norm, 1e-12))
        master = optimizer.apply_gradients({"w": grad}, {"w": master})["w"]
        mx.eval(master, optimizer.state, value, norm)
        if not math.isfinite(value.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError(f"{arm} training produced non-finite values")
        losses.append(value.item())
        gradient_norms.append(norm.item())
        print(f"{arm} step {i + 1}/{steps}, answer CE {value.item():.4f}", flush=True)
    weight, scales, biases = pack(master)
    mx.save_safetensors(str(output), {"weight": weight, "scales": scales, "biases": biases})
    return {
        "arm": arm, "steps": steps, "answer_cross_entropy_before_each_update": losses,
        "unclipped_gradient_l2_norm": gradient_norms,
        "train_and_export_seconds": time.perf_counter() - t0,
        "overlay": output.name, "overlay_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "trainable_parameters": start.size,
        **pack_delta(start, master),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--ontology", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--arm", choices=["both", "qat", "control"], default="both")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.examples <= args.steps or args.lr <= 0 or args.clip <= 0:
        parser.error("Specify positive lr and clip, and 1 <= examples <= steps.")
    arms = ["control", "qat"] if args.arm == "both" else [args.arm]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / f"{name}.safetensors" for name in arms]
    log_path = args.output_dir / "training.json"
    if any(p.exists() for p in [log_path, *outputs]):
        parser.error("Training outputs already exist. Choose a new output directory.")
    source_hashes = checkpoint_files(args.checkpoint)
    tokenizer_hashes = tokenizer_files(args.checkpoint)
    training_sha256 = file_digest(args.train)
    ontology_sha256 = file_digest(args.ontology)
    mx.set_default_device(mx.gpu)
    model, config = load_model(args.checkpoint, lazy=True)
    if config.get("model_type") != "qwen3" or not model.args.tie_word_embeddings:
        raise ValueError("This pilot requires a Qwen3 checkpoint with tied embeddings")
    model.set_dtype(mx.bfloat16)
    model.eval()
    master = model.model.layers[-1].mlp.down_proj.weight
    quantize_projections(model, "int4")
    mx.eval(model.parameters(), master)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("Expected an EOS token for answer-only training")
    samples, ledger = make_examples(
        model.model, tokenizer, args.train, json.loads(args.ontology.read_text()),
        args.examples, args.seed,
    )
    first_features = samples[0][0]
    native_output = model.model.layers[-1].mlp.down_proj(first_features)
    qat_output = project(first_features, master, "qat")
    initial_projection_error = mx.max(mx.abs(qat_output.astype(mx.float32) - native_output)).item()
    if initial_projection_error != 0:
        raise ValueError(f"Initial QAT output differs from deployed INT4: {initial_projection_error}")
    logs = []
    for name, output in zip(arms, outputs):
        logs.append(train_arm(model.model, master, samples, name, args.steps, args.lr, args.clip, output))
    consumed = [ledger[i % len(ledger)] for i in range(args.steps)]
    report = {
        "method": "Single final MLP down projection; incoming activations shared from all-INT4 backbone",
        "checkpoint_directory": args.checkpoint.name, "source_checkpoint_files_sha256": source_hashes,
        "source_tokenizer_files_sha256": tokenizer_hashes, "training_file_sha256": training_sha256,
        "ontology_sha256": ontology_sha256,
        "initial_qat_vs_packed_projection_max_abs_error": initial_projection_error,
        "seed": args.seed, "lr": args.lr, "clip_grad_norm": args.clip, "optimizer": "AdamW, no weight decay",
        "student_nonpadding_task_tokens_per_arm": sum(r["prompt_tokens"] + r["answer_tokens"] for r in consumed),
        "supervised_answer_tokens_per_arm": sum(r["answer_tokens"] for r in consumed),
        "training_records_in_order": ledger, "arms": logs,
    }
    log_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {log_path}", flush=True)


if __name__ == "__main__":
    main()
