"""Counterbalanced comparison on fresh Work-dev requests using the two pinned environments."""
import argparse
import hashlib
import json
import subprocess
import time

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import percentile
from quantstudy.paths import ASSETS, RESULTS, ROOT

ARMS = ("bf16", "control", "int4", "qat")


def merge(arm, block_root, out, block_count=4):
    if not 1 <= block_count <= 4:
        raise ValueError("Expected one to four complete confirmation blocks")
    summaries = []
    records = []
    for index in range(block_count):
        folder = block_root / f"block{index}-{arm}"
        s = json.loads((folder/"summary.json").read_text())
        rows = raw_jsonl(folder/"requests.jsonl")
        if s["offset"] != 64+24*index or len(rows)!=24:
            raise ValueError("Invalid confirmatory block")
        summaries.append(s)
        records.extend(rows)
    ids = [r["id"] for r in records]
    if len(set(ids)) != 24 * block_count:
        raise ValueError("Confirmation IDs repeat")
    for field in ("packages","mode","overlay_sha256","weight_bytes","packed_linear_count"):
        if any(s.get(field)!=summaries[0].get(field) for s in summaries):
            raise ValueError(f"Inconsistent {field} across blocks")
    summary = dict(summaries[0])
    summary.update(samples=len(ids),offset=64,warmup=sum(s["warmup"] for s in summaries),
                   block_size=24,blocks=block_count,load_s=sum(s["load_s"] for s in summaries),
                   panel_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                   process_lifetime_peak_rss_bytes=max(s["process_lifetime_peak_rss_bytes"] for s in summaries))
    summary["power_source_end"] = summaries[-1].get("power_source_end")
    peaks = [s["peak_device_bytes"] for s in summaries if s["peak_device_bytes"] is not None]
    summary["peak_device_bytes"] = max(peaks) if peaks else None
    for field in ("exact","intent_correct","schema_valid","eos","output_tokens"):
        summary[field] = sum(s[field] for s in summaries)
    times = [r["latency_ms"] for r in records]
    summary.update(p50_ms=percentile(times,50),p95_ms=percentile(times,95),mean_ms=sum(times)/len(times))
    out.mkdir(parents=True,exist_ok=True)
    (out/"requests.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def run_backend(backend):
    blocks = RESULTS / "confirmation-blocks" / backend
    interpreter = ROOT / (".venv" if backend == "mlx" else ".venv-torch") / "bin/python"
    for i in range(4):
        for arm in ARMS[i:]+ARMS[:i]:
            target = blocks/f"block{i}-{arm}"
            if (target/"summary.json").exists():
                continue
            if target.exists():
                # Keep incomplete raw observations, then retime the entire block.
                backup = ROOT / ".cache" / "interrupted-confirmation"
                backup.mkdir(parents=True, exist_ok=True)
                target.rename(backup / f"{target.name}-{time.time_ns()}")
            cmd = [
                str(interpreter), "-u", "-m", "quantstudy.evaluation.pilot",
                "--backend", backend, "--mode", arm if arm in {"bf16", "int4"} else "int4",
                "--offset", str(64 + 24 * i), "--count", "24", "--out", str(target),
            ]
            if arm in {"control", "qat"}:
                cmd.extend(["--overlay", str(ASSETS / f"{backend}-recovery48" / f"{arm}.safetensors")])
            print(f"{backend} confirmation block {i + 1}/4, {arm}", flush=True)
            subprocess.run(cmd, check=True)
    for arm in ARMS:
        merge(arm, blocks, RESULTS / f"{backend}-{arm}-confirm96")


def summarize_completed(backend):
    blocks = RESULTS / "confirmation-blocks" / backend
    count = 0
    for i in range(4):
        if not all((blocks / f"block{i}-{arm}" / "summary.json").is_file() for arm in ARMS):
            break
        count += 1
    if not count:
        raise SystemExit(f"No fully paired confirmation blocks for {backend}")
    for arm in ARMS:
        merge(arm, blocks, RESULTS / f"{backend}-{arm}-confirm{24*count}", count)
    print(f"{backend}: merged {count}/4 complete blocks ({24*count} paired requests)")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("both","mlx","torch"), default="both")
    ap.add_argument("--summarize-completed", action="store_true",
                    help="Summarize the longest prefix of fully paired blocks without running inference")
    args=ap.parse_args()
    choice=args.backend
    for backend in (("mlx","torch") if choice=="both" else (choice,)):
        if args.summarize_completed:
            summarize_completed(backend)
        else:
            run_backend(backend)
