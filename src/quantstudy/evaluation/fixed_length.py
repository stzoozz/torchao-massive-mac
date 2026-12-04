"""Check inference speed at identical input and output lengths, separate from task scoring."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt, percentile
from quantstudy.paths import CHECKPOINT, DATA
from quantstudy.workload import stable_order


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["torch","mlx"], required=True)
    ap.add_argument("--mode", choices=["bf16","int4","int4-mlp"], required=True)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"Output already exists: {args.out}")
    if args.count < 1:
        ap.error("--count must be positive")
    if args.backend=="torch":
        from quantstudy.backends.torchao import Backend
    else:
        from quantstudy.backends.mlx import Backend
    model=Backend(str(CHECKPOINT),args.mode)
    rows={r["id"]:r for r in raw_jsonl(DATA/"validation.jsonl")}
    prompt=Prompt(CHECKPOINT,json.loads((DATA/"ontology.json").read_text()))
    order=stable_order(rows,"local-m4/fixed-decode/v1")
    if args.count > len(order)-3:
        ap.error("Panel would overlap the three warm-up requests")
    # An impossible positive stopping ID requires exactly 32 generated tokens.
    # There is no semantic score for this diagnostic.
    stop={2**30}
    def timed(ident):
        ids=prompt.encode(rows[ident]["text"])
        start=perf_counter()
        generated=model.generate(ids,32,stop)
        elapsed=1000*(perf_counter()-start)
        if len(generated)!=32:
            raise RuntimeError("Fixed-length check stopped early")
        return {"id":ident,"prompt_tokens":len(ids),"generated_tokens":len(generated),"ms":elapsed}
    for ident in order[-3:]:
        timed(ident)
    panel=order[:args.count]
    blocks=[]
    for order_ids in (panel, list(reversed(panel))):
        blocks.append([timed(s) for s in order_ids])
    result={"backend":args.backend,"mode":args.mode,"timing":"token IDs to decoded token IDs, 32 steps",
            "block_p50_ms":[percentile([r["ms"] for r in b],50) for b in blocks],
            "block_p95_ms":[percentile([r["ms"] for r in b],95) for b in blocks],"blocks":blocks}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(args.backend,args.mode,result["block_p50_ms"],flush=True)


if __name__=="__main__":
    main()
