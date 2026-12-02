"""Paired, batch-one MASSIVE en-US Work-dev inference on an Apple GPU."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import resource
import subprocess
from pathlib import Path
from time import perf_counter

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from workload import messages_for, stable_order
from semantic_score import parse_json, require_keys, semantic_value

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "assets/Qwen3-1.7B"
DATA = ROOT / "assets/massive/work"
MAX_TOKENS = 192


def raw_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Prompt:
    def __init__(self, checkpoint, ontology):
        config = json.loads((checkpoint / "tokenizer_config.json").read_text())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                             extensions=["jinja2.ext.loopcontrols"])
        self.template = env.from_string(config["chat_template"])
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.ontology = ontology

    def encode(self, text):
        prompt = self.template.render(messages=messages_for(text, self.ontology),
                                      enable_thinking=False, add_generation_prompt=True)
        return self.tokenizer.encode(prompt, add_special_tokens=False).ids


def scored(row, output):
    gold = semantic_value(row["intent"], row["slots"])
    try:
        obj = parse_json(output)
    except (ValueError, RecursionError):
        return False, False, False
    intent_correct = isinstance(obj, dict) and obj.get("intent") == row["intent"]
    try:
        require_keys(obj, ("intent", "slots"))
        value = semantic_value(obj["intent"], obj["slots"])
    except (ValueError, RecursionError):
        return False, intent_correct, False
    return value == gold, intent_correct, True


def percentile(values, pct):
    return sorted(values)[math.ceil(len(values) * pct / 100) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["torch","mlx"], required=True)
    ap.add_argument("--mode", choices=["bf16","int4","int4-mlp","int4-sensitive"], required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--mask", type=Path)
    ap.add_argument("--overlay", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"Choose a new output directory: {args.out}")
    if args.mode == "int4-sensitive" and (args.backend != "torch" or not args.mask):
        ap.error("int4-sensitive requires --backend torch and --mask")
    if args.mask and args.mode != "int4-sensitive":
        ap.error("--mask requires --mode int4-sensitive")
    args.out.mkdir(parents=True)
    if args.overlay and args.mode != "int4":
        raise SystemExit("A recovery overlay requires the corresponding INT4 baseline")
    power_start = subprocess.check_output(["pmset","-g","batt"],text=True).splitlines()[0]
    if args.backend == "torch":
        from torch_backend import Backend
    else:
        from mlx_backend import Backend
    rows = {r["id"]: r for r in raw_jsonl(DATA / "validation.jsonl")}
    ordered = stable_order(rows, "local-m4/work-dev/v1")
    if min(args.offset, args.warmup) < 0 or args.count < 1 or args.offset+args.count > len(ordered)-args.warmup:
        raise ValueError("Invalid panel bounds")
    panel = ordered[args.offset:args.offset+args.count]
    warm = ordered[len(ordered)-args.warmup:]
    prompt = Prompt(CHECKPOINT, json.loads((DATA/"ontology.json").read_text()))
    eos_ids = set(json.loads((CHECKPOINT/"generation_config.json").read_text())["eos_token_id"])
    start = perf_counter()
    if args.mask:
        model = Backend(str(CHECKPOINT), args.mode, mask_path=args.mask)
    elif args.overlay:
        model = Backend(str(CHECKPOINT), args.mode, overlay=str(args.overlay))
    else:
        model = Backend(str(CHECKPOINT), args.mode)
    load_s = perf_counter()-start
    print(f"Loaded {args.backend}/{args.mode} in {load_s:.2f}s, {len(model.quantized_layers)} packed layers; warming", flush=True)

    def infer(row):
        begin = perf_counter()
        input_ids = prompt.encode(row["text"])
        generated = model.generate(input_ids,MAX_TOKENS,eos_ids)
        output = prompt.tokenizer.decode(generated,skip_special_tokens=True)
        latency = (perf_counter()-begin)*1000
        exact, intent, valid = scored(row, output)
        return dict(id=row["id"], text=row["text"], gold_intent=row["intent"], gold_slots=row["slots"],
                    output=output, input_tokens=len(input_ids), output_tokens=len(generated),
                    reached_eos=bool(generated) and generated[-1] in eos_ids, exact=exact,
                    intent_correct=intent, schema_valid=valid, latency_ms=latency)

    for ident in warm:
        infer(rows[ident])
    model.reset_peak_memory()
    results = []
    with (args.out/"requests.jsonl").open("x") as destination:
        for i,ident in enumerate(panel,1):
            result = infer(rows[ident])
            results.append(result)
            destination.write(json.dumps(result,ensure_ascii=False)+"\n")
            destination.flush()
            if i==1 or i%16==0:
                print(f"{args.backend}/{args.mode}: {i}/{len(panel)}, {sum(r['exact'] for r in results)} exact",flush=True)
    times = [r["latency_ms"] for r in results]
    packages = {}
    for name in ("torch","torchao","mlx","mlx-lm","transformers","tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    summary = dict(backend=args.backend, mode=args.mode, overlay=args.overlay.name if args.overlay else None,
                   overlay_sha256=hashlib.sha256(args.overlay.read_bytes()).hexdigest() if args.overlay else None,
                   mask_sha256=hashlib.sha256(args.mask.read_bytes()).hexdigest() if args.mask else None,
                   packages=packages, platform=platform.platform(), offset=args.offset,
                   power_source_start=power_start,
                   power_source_end=subprocess.check_output(["pmset","-g","batt"],text=True).splitlines()[0],
                   samples=len(panel), warmup=len(warm), max_new_tokens=MAX_TOKENS,
                   panel_sha256=hashlib.sha256("\n".join(panel).encode()).hexdigest(),
                   load_s=load_s, weight_bytes=model.weight_bytes,
                   packed_linear_count=len(model.quantized_layers), peak_device_bytes=model.peak_memory_bytes(),
                   memory_method=getattr(model,"memory_method","MLX Metal peak active memory after warmup"),
                   process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   exact=sum(r["exact"] for r in results), intent_correct=sum(r["intent_correct"] for r in results),
                   schema_valid=sum(r["schema_valid"] for r in results), eos=sum(r["reached_eos"] for r in results),
                   output_tokens=sum(r["output_tokens"] for r in results),
                   p50_ms=percentile(times,50),p95_ms=percentile(times,95),mean_ms=sum(times)/len(times))
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:summary[k] for k in ("samples","exact","schema_valid","weight_bytes","p95_ms")}),flush=True)


if __name__=="__main__":
    main()
