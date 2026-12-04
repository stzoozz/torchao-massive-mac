"""Measure warmed, batch-one generation from raw MASSIVE text to decoded output."""

import hashlib
import importlib.metadata
import json
import platform
import resource
import subprocess
from time import perf_counter

from quantstudy.evaluation.protocol import MAX_TOKENS, percentile, scored


def measure_requests(model, prompt, eos_ids, rows, warm, panel, out, metadata):
    """Write every completed request immediately; publish the summary only on success."""
    if not panel or set(panel).intersection(warm):
        raise ValueError("Evaluation requires a nonempty panel disjoint from warmup requests")

    def power_source():
        return subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]

    def infer(row):
        start = perf_counter()
        inputs = prompt.encode(row["text"])
        tokens = model.generate(inputs, MAX_TOKENS, eos_ids)
        output = prompt.tokenizer.decode(tokens, skip_special_tokens=True)
        milliseconds = 1000 * (perf_counter() - start)
        exact, intent, valid = scored(row, output)
        return {
            "id": row["id"], "text": row["text"], "gold_intent": row["intent"],
            "gold_slots": row["slots"], "output": output, "input_tokens": len(inputs),
            "output_tokens": len(tokens), "reached_eos": bool(tokens) and tokens[-1] in eos_ids,
            "exact": exact, "intent_correct": intent, "schema_valid": valid, "latency_ms": milliseconds,
        }

    power_start = power_source()
    for ident in warm:
        infer(rows[ident])
    model.reset_peak_memory()
    results = []
    with (out / "requests.jsonl").open("x") as handle:
        for index, ident in enumerate(panel, 1):
            result = infer(rows[ident])
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index == 1 or index % 16 == 0:
                print(f"{metadata['backend']}/{metadata['mode']}: {index}/{len(panel)}", flush=True)
    times = [r["latency_ms"] for r in results]
    packages = {}
    for name in ("torch", "torchao", "mlx", "mlx-lm", "transformers", "tokenizers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    with_slots = [r for r in results if r["gold_slots"]]
    summary = {
        **metadata, "samples": len(panel), "warmup": len(warm), "max_new_tokens": MAX_TOKENS,
        "packages": packages, "platform": platform.platform(), "power_source_start": power_start,
        "power_source_end": power_source(), "weight_bytes": model.weight_bytes,
        "packed_linear_count": len(model.quantized_layers), "peak_device_bytes": model.peak_memory_bytes(),
        "memory_method": getattr(model, "memory_method", "MLX Metal peak active memory after warmup"),
        "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "panel_sha256": hashlib.sha256("\n".join(panel).encode()).hexdigest(),
        "exact": sum(r["exact"] for r in results), "intent_correct": sum(r["intent_correct"] for r in results),
        "schema_valid": sum(r["schema_valid"] for r in results), "eos": sum(r["reached_eos"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
        "with_slots": len(with_slots), "exact_with_slots": sum(r["exact"] for r in with_slots),
        "p50_ms": percentile(times, 50), "p95_ms": percentile(times, 95), "mean_ms": sum(times) / len(times),
    }
    pending = out / "summary.tmp"
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(out / "summary.json")
    return summary
