"""Verify and compare the MLX precision study from its saved per-request outputs."""

import argparse
import json
import math

import numpy as np

from quantstudy.analysis.compare import slot_stats
from quantstudy.data.records import raw_jsonl, write_text
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt
from quantstudy.paths import ASSETS, RESULTS
from quantstudy.studies.design import FUSED, ORIGINAL, OUT, STUDIES
from quantstudy.validation.precision import (
    check_fields,
    checkpoint_hashes,
    counts,
    digest,
    expected_layout,
    id_digest,
    read,
    verified_block,
)
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order


def aggregate(blocks):
    rows = [r for _, block in blocks for r in block]
    reports = [s for s, _ in blocks]
    result = counts(rows)
    fixed = ("inference_path", "checkpoint", "checkpoint_files_sha256", "overlay", "overlay_sha256", "mode", "weight_bytes",
             "packed_bit_counts", "packages", "platform", "group_size", "tokenizer_files_sha256",
             "data_sha256", "ontology_sha256")
    reference = {k: reports[0][k] for k in fixed}
    for key in ("precision_mask_sha256", "embedding_bits", "embedding_weight_bytes", "embedding_group_size", "shared_embedding_output_head"):
        if key in reports[0]:
            reference[key] = reports[0][key]
    for report in reports[1:]:
        check_fields(report, reference, "aggregated blocks")
    result.update(reference, blocks=len(blocks), block_size=reports[0]["samples"],
                  panel_sha256=id_digest([r["id"] for r in rows]), panel_ids=[r["id"] for r in rows],
                  strict_accuracy=result["exact"]/len(rows), slot_metrics=slot_stats(rows),
                  mean_output_tokens=result["output_tokens"]/len(rows),
                  peak_device_bytes=max(s["peak_device_bytes"] for s in reports),
                  block_p95_ms=[s["p95_ms"] for s in reports],
                  power_sources=sorted({s[k] for s in reports for k in ("power_source_start", "power_source_end")}))
    return result


def compare(reference_name, candidate_name, reference_blocks, candidate_blocks):
    common = min(len(reference_blocks), len(candidate_blocks))
    left = [r for _, rows in reference_blocks[:common] for r in rows]
    right = [r for _, rows in candidate_blocks[:common] for r in rows]
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Paired comparisons require identical request IDs and order")
    block_size = reference_blocks[0][0]["samples"]
    n = len(left)
    diff = np.array([int(y["exact"]) - int(x["exact"]) for x, y in zip(left, right)])
    times_ref = np.array([r["latency_ms"] for r in left])
    times_cand = np.array([r["latency_ms"] for r in right])
    both_exact = np.array([x["exact"] and y["exact"] for x, y in zip(left, right)])
    # Resample the same request indices for both arms, retaining each timing block's size.
    rng = np.random.default_rng(17)
    idx = np.concatenate([i * block_size + rng.integers(block_size, size=(4000, block_size))
                          for i in range(common)], axis=1)
    differences = 100 * diff[idx].mean(axis=1)
    k = math.ceil(.95*n)-1
    def p95_at_indices(times):
        return np.partition(times[idx], k, axis=1)[:, k]
    speed_ratios = p95_at_indices(times_ref) / p95_at_indices(times_cand)
    examples = []
    for sign in (1, -1):
        for i in np.nonzero(diff == sign)[0][:3]:
            x, y = left[i], right[i]
            examples.append({"regained": sign == 1, "id": x["id"], "text": x["text"],
                             "gold": {"intent": x["gold_intent"], "slots": x["gold_slots"]},
                             "reference_output": x["output"], "candidate_output": y["output"]})
    return {
        "reference": reference_name, "candidate": candidate_name, "paired_samples": n,
        "reference_exact": sum(r["exact"] for r in left), "candidate_exact": sum(r["exact"] for r in right),
        "regained": int((diff==1).sum()), "lost": int((diff==-1).sum()),
        "accuracy_change_pp": float(100 * diff.mean()),
        "accuracy_change_95pct_pp": np.quantile(differences, [.025,.975], method="inverted_cdf").tolist(),
        "p95_speedup": float(np.sort(times_ref)[k] / np.sort(times_cand)[k]),
        "both_exact_requests": int(both_exact.sum()),
        "both_exact_median_paired_speedup": (
            float(np.median(times_ref[both_exact] / times_cand[both_exact])) if both_exact.any() else None
        ),
        "p95_speedup_95pct": np.quantile(speed_ratios, [.025,.975], method="inverted_cdf").tolist(),
        "weight_saving_pct": 100 * (1-candidate_blocks[0][0]["weight_bytes"]/reference_blocks[0][0]["weight_bytes"]),
        "changed_examples": examples,
    }


def pareto_front(rows):
    # Maximize exact matches on an identical panel, minimize packed bytes and end-to-end P95.
    front = []
    for name, row in rows.items():
        dominated = any(
            other["exact"] >= row["exact"] and other["weight_bytes"] <= row["weight_bytes"]
            and other["p95_ms"] <= row["p95_ms"]
            and (other["exact"], other["weight_bytes"], other["p95_ms"]) !=
                (row["exact"], row["weight_bytes"], row["p95_ms"])
            for other in rows.values()
        )
        if not dominated:
            front.append(name)
    return front


def summarize_study(study, partial):
    arms, seed, start, blocks, size = STUDIES[study]
    dataset = study.split("-")[0]
    data = ASSETS / dataset / "work"
    gold = {r["id"]:r for r in raw_jsonl(data/"validation.jsonl")}
    order = stable_order(gold, seed)
    ontology = read(data/"ontology.json")
    prompt = Prompt(ORIGINAL, ontology)
    planned = order[start:start+blocks*size]
    lengths = {i:len(prompt.encode(gold[i]["text"])) for i in planned}
    common_fields = {
        "backend":"mlx", "inference_path":PRECISION_INFERENCE_PATH, "seed":seed,
        "split":"validation", "samples":size, "warmup":3,
        "max_new_tokens":MAX_TOKENS, "data_sha256":digest(data/"validation.jsonl"),
        "ontology_sha256":digest(data/"ontology.json"),
        "tokenizer_files_sha256":{n:digest(ORIGINAL/n) for n in ("tokenizer.json","tokenizer_config.json","generation_config.json")},
    }
    collected = {}
    metadata = {}
    for name,(checkpoint,mode,overlay) in arms.items():
        collected[name] = []
        for block in range(blocks):
            folder = OUT / study / "blocks" / f"{block}-{name}"
            if not (folder/"summary.json").exists():
                if partial:
                    break
                raise ValueError(f"Missing completed block in {folder}; pass --partial for an interim report")
            record_name = FUSED.name if checkpoint == ORIGINAL else checkpoint.name
            training = read(RESULTS / f"{record_name}-training.json")
            weights = checkpoint_hashes(checkpoint, training, check_disk=not partial)
            if checkpoint != ORIGINAL:
                if digest(data/"train.jsonl") != training["train_dataset_sha256"]:
                    raise ValueError(f"Wrong training split for {checkpoint.name}")
                fitted = {r["id"] for r in training["training_records"]}
                if fitted & gold.keys() or len(fitted) != len(training["training_records"]):
                    raise ValueError(f"Repeated or held-out training ID in {checkpoint.name}")
            start_at = start + block*size
            want = {**common_fields, **expected_layout(checkpoint,mode,weights), "mode":mode,
                    "checkpoint":checkpoint.name, "checkpoint_files_sha256":weights, "offset":start_at,
                    "overlay":overlay.name if overlay else None, "overlay_sha256":digest(overlay) if overlay else None}
            if overlay:
                recovery_record = "strong-w4-training.json" if study == "massive-strong" else "adapted-w4-training.json"
                documented = read(OUT/recovery_record)
                if documented["source_adapted_weight_sha256"] != training["model_sha256"]:
                    raise ValueError(f"Recovery base does not match {checkpoint.name}")
                fitted = {r["id"] for r in training["training_records"]}
                recovery_ids = [r["id"] for r in documented["training_records_in_order"]]
                train_ids = {r["id"] for r in raw_jsonl(data/"train.jsonl")}
                if (len(set(recovery_ids)) != len(recovery_ids) or set(recovery_ids) & fitted or
                        not set(recovery_ids).issubset(train_ids) or set(recovery_ids) & gold.keys()):
                    raise ValueError(f"Invalid recovery training IDs for {checkpoint.name}")
                training_log=read(overlay.parent/"training.json")
                check_fields(documented,training_log,OUT/recovery_record)
                arm=next(r for r in training_log["arms"] if r["overlay"] == overlay.name)
                if arm["overlay_sha256"] != want["overlay_sha256"]:
                    raise ValueError(f"Overlay digest mismatch in {overlay}")
            report, rows = verified_block(folder, want, gold, lengths, order[start_at:start_at+size])
            runtime = {k:report[k] for k in ("platform","packages")}
            if metadata:
                check_fields(runtime, metadata, f"{study} shared runtime")
            else:
                metadata = runtime
            collected[name].append((report,rows))
    registry = {n:len(b) for n,b in collected.items()}
    available = {n:b for n,b in collected.items() if b}
    aggregates = {n:aggregate(b) for n,b in available.items()}
    baseline = "adapted-bf16" if "adapted-bf16" in arms else "original-bf16"
    pairs = [(baseline,n) for n in available if n!=baseline]
    if baseline == "adapted-bf16" and "original-bf16" in arms:
        pairs.append(("original-bf16", baseline))
    for ref in ("adapted-w4", "adapted-w4-control"):
        if ref in arms:
            pairs.append((ref,"adapted-w4-qat"))
    paired = [compare(a,b,available[a],available[b]) for a,b in pairs if a in available and b in available]
    eligible = [n for n in arms if baseline == "original-bf16" or not n.startswith("original-")]
    prefix = min((registry[n] for n in eligible),default=0)
    panel_rows = {n:aggregate(collected[n][:prefix]) for n in eligible} if prefix else {}
    frontier = pareto_front(panel_rows)
    # The less restrictive embedding treatment is also summarized separately from the decoder-only search.
    core = {n:s for n,s in panel_rows.items() if "embedding_bits" not in s}
    result = {
        "dataset":dataset, "reference":baseline, "planned_blocks":blocks, "block_size":size,
        "planned_start":start, "seed":seed, "completed_prefix_per_arm":registry,
        "complete":all(v==blocks for v in registry.values()), "arms":aggregates, "paired":paired,
        "pareto":{"paired_samples":prefix*size,"eligible":eligible,"on_front":frontier,
                  "decoder_only_front":pareto_front(core),
                  "matched_metrics":{n:{k:v[k] for k in ("exact","samples","weight_bytes","p95_ms")} for n,v in panel_rows.items()}},
    }
    return result, collected


def external_baselines(studies, runs):
    for name, study in studies.items():
        if study["reference"] != "adapted-bf16" or not runs[name].get("adapted-bf16"):
            continue
        if runs[name].get("original-bf16"):
            continue
        for other, stock_study in studies.items():
            source = runs[other].get("original-bf16")
            panel_keys = ("dataset", "seed", "planned_start", "block_size")
            if other == name or not source or any(study[k] != stock_study[k] for k in panel_keys):
                continue
            for candidate in ("adapted-bf16", "adapted-w4"):
                target = runs[name].get(candidate)
                if not target:
                    continue
                source_meta, target_meta = source[0][0], target[0][0]
                fields = ("inference_path", "platform", "packages", "data_sha256", "tokenizer_files_sha256", "ontology_sha256")
                check_fields(target_meta, {k:source_meta[k] for k in fields}, f"{other} → {name}")
                paired = compare(f"{other}/original-bf16", f"{name}/{candidate}", source, target)
                paired["timing_note"] = "Recorded in separate experiment passes on the same request identities."
                study["paired"].append(paired)
            break


def markdown(results):
    title = "Interim precision measurements" if results["interim"] else "Precision measurements"
    lines = [f"# {title}", "", results["timing"], "", results["intervals"], "", results["pareto_definition"], ""]
    if results["interim"]:
        lines.extend([results["interim_policy"], ""])
    for name, study in results["studies"].items():
        lines.extend([f"## {name}", "", "| Arm | Strict correct | Correct with gold slots | Intent | Valid JSON schema | Weight GB | Peak GB | P50 ms | P95 ms | Output tokens per request |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, a in study["arms"].items():
            lines.append(f"| {arm} | {a['exact']}/{a['samples']} | {a['exact_with_slots']}/{a['with_slots']} | {a['intent_correct']}/{a['samples']} | {a['schema_valid']}/{a['samples']} | {a['weight_bytes']/1e9:.3f} | {a['peak_device_bytes']/1e9:.3f} | {a['p50_ms']:.0f} | {a['p95_ms']:.0f} | {a['mean_output_tokens']:.1f} |")
        lines.extend(["", "| Reference → candidate | Paired N | Accuracy change, pp [95%] | Gained / lost | P95 speedup [95%] | Weights saved |",
                      "|---|---:|---:|---:|---:|---:|"])
        for a in study["paired"]:
            lo, hi = a["accuracy_change_95pct_pp"]
            slo, shi = a["p95_speedup_95pct"]
            lines.append(f"| {a['reference']} → {a['candidate']} | {a['paired_samples']} | {a['accuracy_change_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {a['regained']} / {a['lost']} | {a['p95_speedup']:.2f}× [{slo:.2f}, {shi:.2f}] | {a['weight_saving_pct']:.1f}% |")
        front = study["pareto"]
        if front["paired_samples"]:
            lines += ["", f"On the observed frontier over {front['paired_samples']} paired requests: " + ", ".join(front["on_front"]) + ".",
                      "", "Decoder-only frontier: " + ", ".join(front["decoder_only_front"]) + "."]
        else:
            lines += ["", "The eligible arms have not yet all completed a shared timing block."]
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Write summary.partial.json from completed prefixes; keep the full report")
    args = parser.parse_args()
    studies, runs = {}, {}
    for name in STUDIES:
        studies[name], runs[name] = summarize_study(name,args.partial)
    external_baselines(studies,runs)
    result = {
        "interim":args.partial, "inference_path":PRECISION_INFERENCE_PATH,
        "timing":"Nearest-rank P95 across all included raw-text-to-decoded-output requests, after three excluded warmups per block.",
        "intervals":"Pointwise 95% percentile bootstrap intervals from 4,000 paired request resamples stratified by block, seeded at 17. They quantify request-sampling uncertainty; delay drift, machine variation and selection over multiple candidates are outside these intervals.",
        "pareto_definition":"On a shared request panel, maximize strict exact accuracy and minimize model tensor bytes and P95. Another arm dominates if it is at least as good on all three and strictly better on one. Pareto membership describes observed point estimates.",
        "interim_policy":"Arm tables use that arm's contiguous completed prefix. Each comparison uses the longest shared prefix for its pair. The Pareto front uses the longest prefix shared by all eligible candidates.",
        "studies":studies,
    }
    dest = OUT / ("summary.partial.json" if args.partial else "summary.json")
    if dest.exists():
        prev = read(dest)["studies"]
        for name,study in prev.items():
            now = studies.get(name,{}).get("completed_prefix_per_arm",{})
            if any(now.get(arm,0) < size for arm,size in study["completed_prefix_per_arm"].items()):
                raise ValueError(f"Existing {dest.name} has more complete blocks")
    dest.parent.mkdir(parents=True,exist_ok=True)
    write_text(dest, json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False) + "\n")
    write_text(dest.with_suffix(".md"), markdown(result))
    for name, study in studies.items():
        print(name, study["completed_prefix_per_arm"], "Pareto", study["pareto"]["on_front"])
    print(dest)


if __name__ == "__main__":
    main()
