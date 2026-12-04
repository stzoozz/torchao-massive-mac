"""Adapt the released BF16 Qwen3 model using answer-only LoRA on the MASSIVE training split."""
import argparse
import hashlib
import json
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models.base import create_causal_mask
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.utils import load_model, save_model

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt
from quantstudy.paths import CHECKPOINT, DATA
from quantstudy.workload import stable_order, target_answer


class PrefixCache:
    """Compute or reuse exactly the shared, causal system-prompt keys and values."""

    def __init__(self, state=None):
        self.state = state
        self.offset = 0 if state is None else state[0].shape[2]

    def update_and_fetch(self, keys, values):
        if self.state is None:
            self.state = keys, values
            return self.state
        return tuple(mx.concatenate((mx.broadcast_to(prefix, (suffix.shape[0], *prefix.shape[1:])), suffix), axis=2)
                     for prefix, suffix in zip(self.state, (keys, values)))


def ordered_training(path, count, seed):
    rows = raw_jsonl(path)
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or not 0 < count <= len(rows):
        raise ValueError("Invalid number of distinct training examples")
    order = stable_order(by_id, f"massive-bf16-lora/train/{seed}")
    groups = defaultdict(list)
    for ident in order:
        groups[by_id[ident]["intent"]].append(ident)
    # Reserve up to four examples per intent, then fill with hash-sampled rows.
    guaranteed = {ident for group in groups.values() for ident in group[:min(4,count//len(groups))]}
    chosen = guaranteed | set([i for i in order if i not in guaranteed][:count-len(guaranteed)])
    return [by_id[i] for i in order if i in chosen]


def encode_rows(rows, checkpoint, train_dir):
    prompt = Prompt(checkpoint, json.loads((train_dir/"ontology.json").read_text()))
    eos = json.loads((checkpoint/"config.json").read_text())["eos_token_id"]
    examples = []
    for row in rows:
        x = prompt.encode(row["text"])
        y = prompt.tokenizer.encode(target_answer(row), add_special_tokens=False).ids + [eos]
        examples.append((x, y))
    prefix_length = 0
    for tokens in zip(*(x for x, _ in examples)):
        if len(set(tokens)) > 1:
            break
        prefix_length += 1
    # Keep at least one prediction position in each suffix.
    prefix_length = min(prefix_length, min(len(x) for x, _ in examples)-1)
    return examples, examples[0][0][:prefix_length]


def run_prefix(h, blocks):
    states = []
    for layer in blocks:
        cache = PrefixCache()
        h = layer(h, "causal", cache)
        states.append(cache.state)
    return h, states


def run_suffix(h, blocks, states, prefix_len):
    mask = create_causal_mask(h.shape[1], offset=prefix_len)
    for layer, state in zip(blocks, states):
        h = layer(h, mask, PrefixCache(state))
    return h


def batch_inputs(examples, prefix_len):
    suffixes = [x[prefix_len:]+y[:-1] for x, y in examples]
    max_width = max(map(len,suffixes))
    ids = mx.array([s+[0]*(max_width-len(s)) for s in suffixes])
    batch, pos, label = [], [], []
    for i, (x,y) in enumerate(examples):
        first = len(x)-prefix_len-1
        batch.extend([i]*len(y))
        pos.extend(range(first, first+len(y)))
        label.extend(y)
    return ids, mx.array(batch), mx.array(pos), mx.array(label)


def assign_adapters(model, top, rank, scale):
    model.freeze()
    installed = []
    for idx in range(len(model.layers)-top,len(model.layers)):
        layer = model.layers[idx]
        names = [(layer.self_attn,k,"self_attn") for k in ("q_proj","k_proj","v_proj","o_proj")]
        names += [(layer.mlp,k,"mlp") for k in ("gate_proj","up_proj","down_proj")]
        for module, key, group in names:
            adapter = LoRALinear.from_base(getattr(module, key), r=rank, dropout=0., scale=scale)
            setattr(module, key, adapter)
            installed.append((module, key, f"model.layers.{idx}.{group}.{key}"))
    bad = [name for name,_ in tree_flatten(model.trainable_parameters()) if not name.endswith(("lora_a","lora_b"))]
    if bad:
        raise RuntimeError(f"Unexpected trainable base parameters: {bad}")
    return installed


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--train-dir", type=Path, default=DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--examples", type=int, default=768)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--scale", type=float, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=43)
    args = p.parse_args()
    if args.out.exists() or args.record.exists():
        p.error("Use a fresh export directory and record path")
    if not 1 <= args.batch <= args.examples or min(args.rank,args.lr,args.scale)<=0:
        p.error("Invalid training settings")
    mx.set_default_device(mx.gpu)
    mx.random.seed(args.seed)
    start = time.monotonic()
    model, config = load_model(args.checkpoint, lazy=True)
    if config["model_type"] != "qwen3" or not 1 <= args.layers < len(model.layers):
        p.error("Expected Qwen3 with at least one frozen upstream block")
    model.set_dtype(mx.bfloat16)
    model.eval()
    net = model.model
    rows = ordered_training(args.train_dir/"train.jsonl", args.examples, args.seed)
    examples, prefix = encode_rows(rows, args.checkpoint, args.train_dir)
    pre, post = net.layers[:-args.layers], net.layers[-args.layers:]
    prefix_h, frozen_kv = run_prefix(net.embed_tokens(mx.array([prefix])), pre)
    mx.eval(prefix_h, frozen_kv)
    # The ordinary full forward can use different Metal kernels from prefix/suffix;
    # check numerics at real answer positions before using the optimized training path.
    ids, bi, pi, labels = batch_inputs(examples[:1], len(prefix))
    with_prefix = run_suffix(net.embed_tokens(ids), pre, frozen_kv, len(prefix))
    _, top_kv = run_prefix(prefix_h, post)
    processed = run_suffix(with_prefix, post, top_kv, len(prefix))
    optimized = net.embed_tokens.as_linear(net.norm(processed[bi,pi])).astype(mx.float32)
    full_ids = mx.array([examples[0][0]+examples[0][1][:-1]])
    direct = model(full_ids)[0,-len(examples[0][1]):].astype(mx.float32)
    matches = float(mx.mean(mx.argmax(optimized,axis=-1)==mx.argmax(direct,axis=-1)).item())
    loss_delta = float(mx.abs(nn.losses.cross_entropy(optimized,labels,reduction="mean")
                            -nn.losses.cross_entropy(direct,labels,reduction="mean")).item())
    if matches<0.70 or loss_delta>0.2:
        raise ValueError(f"Cached prefix disagrees with full forward: agreement={matches}, loss delta={loss_delta}")
    installed = assign_adapters(model,args.layers,args.rank,args.scale)
    count = sum(v.size for _,v in tree_flatten(model.trainable_parameters()))
    print(f"shared_tokens={len(prefix)} trainable={count} full/cached_top1={matches:.4f} loss_delta={loss_delta:.5f}",flush=True)
    def loss_fn(m, lower, bid, pos, targets):
        top = m.model.layers[-args.layers:]
        _, kv = run_prefix(prefix_h, top)
        hidden = run_suffix(lower, top, kv, len(prefix))
        logits = m.model.embed_tokens.as_linear(m.model.norm(hidden[bid,pos])).astype(mx.float32)
        return nn.losses.cross_entropy(logits,targets,reduction="mean")
    grad_fn = nn.value_and_grad(model,loss_fn)
    optimizer = optim.AdamW(learning_rate=args.lr,weight_decay=0.)
    steps=[]
    training_start = time.monotonic()
    for offset in range(0,len(examples),args.batch):
        ids, bi, pi, labels = batch_inputs(examples[offset:offset+args.batch],len(prefix))
        lower = run_suffix(net.embed_tokens(ids),pre,frozen_kv,len(prefix))
        loss, grads = grad_fn(model,mx.stop_gradient(lower),bi,pi,labels)
        grads, norm = optim.clip_grad_norm(grads,1.0)
        optimizer.update(model,grads)
        mx.eval(loss,norm,model.trainable_parameters(),optimizer.state)
        value = loss.item()
        if not math.isfinite(value) or not math.isfinite(norm.item()):
            raise ValueError("Non-finite gradient or loss")
        seen = min(offset+args.batch,len(examples))
        steps.append({"examples_seen":seen,"loss":value,"grad_norm":norm.item(),"elapsed_seconds":time.monotonic()-training_start})
        if len(steps)==1 or len(steps)%16==0 or seen==len(examples):
            print(f"trained={seen}/{len(examples)} step={len(steps)} loss={value:.4f} elapsed={steps[-1]['elapsed_seconds']:.1f}s",flush=True)
    duration=time.monotonic()-training_start
    tmp = args.out.with_name(args.out.name+".incomplete")
    tmp.mkdir(parents=True)
    for module,key,_ in installed:
        setattr(module,key,getattr(module,key).fuse())
    mx.eval(model.parameters())
    save_model(tmp,model)
    for fname in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","LICENSE"):
        shutil.copy2(args.checkpoint/fname,tmp/fname)
    reference_logits = model(full_ids)[0,-1].astype(mx.float32)
    restored,_ = load_model(tmp, lazy=True)
    restored_logits = restored(full_ids)[0,-1].astype(mx.float32)
    reload_error = mx.max(mx.abs(reference_logits-restored_logits)).item()
    if reload_error != 0:
        raise RuntimeError(f"Fused checkpoint reload mismatch: {reload_error}")
    ledger=[{"id":r["id"],"prompt":len(x),"answer":len(y)} for r,(x,y) in zip(rows,examples)]
    budget=sum(r["prompt"]+r["answer"] for r in ledger)
    record={
        "source_checkpoint":args.checkpoint.name, "source_config_sha256":sha(args.checkpoint/"config.json"),
        "source_weights_sha256":{p.name:sha(p) for p in sorted(args.checkpoint.glob("*.safetensors"))},
        "released_model_revision":"70d244cc86ccca08cf5af4e1e306ecf908b1ad5e" if args.checkpoint.resolve()==CHECKPOINT.resolve() else None,
        "train_dataset_sha256":sha(args.train_dir/"train.jsonl"),
        "tokenizer_sha256":sha(tmp/"tokenizer.json"),"model_sha256":{p.name:sha(p) for p in sorted(tmp.glob("*.safetensors"))},
        "checkpoint":args.out.name,"layers":args.layers,"rank":args.rank,"lora_scale":args.scale,"lr":args.lr,
        "seed":args.seed,"batch_size":args.batch,"optimizer":"AdamW with FP32 LoRA parameters, no weight decay and unit gradient-norm clipping",
        "trainable_parameters":count,"projections":[name for _,_,name in installed],
        "shared_prefix_tokens":len(prefix),"initial_reference_vs_cached_answer_top1_agreement":matches,
        "initial_reference_vs_cached_mean_answer_loss_abs_delta":loss_delta,"fused_vs_reloaded_max_logit_error":reload_error,
        "selection":"Reserve up to four hash-sampled rows per intent, fill remaining quota in hash order. One pass. No validation-based checkpoint selection.",
        "training_records":ledger,"steps":steps,"task_tokens":budget,"supervised_answer_tokens":sum(i["answer"] for i in ledger),
        "training_seconds":duration,"run_seconds":time.monotonic()-start,"peak_mlx_bytes":mx.get_peak_memory()
    }
    tmp.rename(args.out)
    args.record.parent.mkdir(parents=True,exist_ok=True)
    args.record.write_text(json.dumps(record,indent=2)+"\n")
    print(f"exported={args.out} seconds={duration:.1f}",flush=True)


if __name__=="__main__":
    main()
