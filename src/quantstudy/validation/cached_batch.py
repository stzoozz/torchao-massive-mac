"""Compare the token sequences, accuracy and timing of two recorded Apple-GPU quality screens."""
import argparse
import json
from pathlib import Path

from quantstudy.data.records import raw_jsonl
from quantstudy.workload import PRECISION_INFERENCE_PATH


def compare(original, cached):
    from quantstudy.evaluation.cached_batch import CACHED_PATH

    a, b = (json.loads((folder/"summary.json").read_text()) for folder in (original, cached))
    if a["inference_path"] != PRECISION_INFERENCE_PATH or b["inference_path"] != CACHED_PATH:
        raise ValueError("Supply full-prefill and static-prefix runs, in that order")
    fields = ("mode","seed","checkpoint_files_sha256","overlay_sha256","data_sha256","ontology_sha256",
              "tokenizer_files_sha256","packed_bit_counts","batch_size","max_new_tokens","precision_mask_sha256")
    if any(a.get(k) != b.get(k) for k in fields):
        raise ValueError("Quality runs use different model, precision, data or batch settings")
    baseline, candidate = (raw_jsonl(folder/"requests.jsonl") for folder in (original, cached))
    start = b["offset"] - a["offset"]
    reference = baseline[start:start+len(candidate)]
    if (start < 0 or start % a["batch_size"] or [r["id"] for r in reference] != [r["id"] for r in candidate]
            or (len(candidate) % a["batch_size"] and start + len(candidate) != len(baseline))):
        raise ValueError("Candidate must match baseline IDs in exactly the same complete batches")
    differences = []
    same_tokens = same_score = same_eos = 0
    for x, y in zip(reference, candidate):
        if (x["text"],x["gold_intent"],x["gold_slots"]) != (y["text"],y["gold_intent"],y["gold_slots"]):
            raise ValueError(f"Gold mismatch for {x['id']}")
        tokens = x["generated_ids"] == y["generated_ids"]
        score = x["exact"] == y["exact"]
        eos = x["reached_eos"] == y["reached_eos"]
        same_tokens += tokens
        same_score += score
        same_eos += eos
        if not tokens or not score or not eos:
            differences.append({"id": x["id"], "baseline": x["output"], "cached": y["output"],
                                "baseline_exact": x["exact"], "cached_exact": y["exact"]})
    report = {"n":len(candidate), "identical_token_sequences":same_tokens, "same_strict_score":same_score,
              "same_eos":same_eos, "baseline_exact":sum(r["exact"] for r in reference),
              "cached_exact":sum(r["exact"] for r in candidate), "differences":differences,
              "cached_prefix_tokens":b["static_prefix_tokens"], "cached_requests_per_second":b["requests_per_second"]}
    if start==0 and len(baseline)==len(candidate):
        report.update(full_requests_per_second=a["requests_per_second"],
                      matched_panel_wall_speedup=a["wall_seconds"]/b["wall_seconds"])
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", required=True, nargs=2, type=Path, metavar=("FULL_DIR", "CACHED_DIR"))
    args = parser.parse_args()
    compare(*args.compare)


if __name__ == "__main__":
    main()
