"""Verify and compare the MLX precision study from its saved per-request outputs."""

import argparse
from functools import cache
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from benchmark import MAX_TOKENS, Prompt, percentile, raw_jsonl, scored
from compare_runs import load_run, slot_stats
from run_precision_study import ASSETS, FUSED, ORIGINAL, OUT, ROOT, STUDIES
from workload import stable_order


@cache
def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def id_digest(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def check_fields(actual, expected, where):
    for key, value in expected.items():
        if key not in actual or actual[key] != value:
            raise ValueError(f"Unexpected {key} in {where}: expected {value!r}, found {actual.get(key)!r}")


def counts(rows):
    slots = [r for r in rows if r["gold_slots"]]
    ms = [r["latency_ms"] for r in rows]
    return {
        "samples": len(rows), "exact": sum(r["exact"] for r in rows),
        "intent_correct": sum(r["intent_correct"] for r in rows),
        "schema_valid": sum(r["schema_valid"] for r in rows), "with_slots": len(slots),
        "exact_with_slots": sum(r["exact"] for r in slots), "eos": sum(r["reached_eos"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "mean_ms": sum(ms)/len(ms),
    }


def checkpoint_hashes(checkpoint, training, check_disk):
    key = "source_weights_sha256" if checkpoint == ORIGINAL else "model_sha256"
    weights = training[key]
    if check_disk:
        files = {p.name: digest(p) for p in checkpoint.glob("model*.safetensors")}
        if files != weights:
            raise ValueError(f"Checkpoint weights differ from the training manifest for {checkpoint.name}")
    return {"config.json": digest(checkpoint / "config.json"), **weights}


def layout(config, mode):
    """Independently derive storage from Qwen3 geometry, two BF16 parameters per group."""
    h, d, layers = (config[k] for k in ("hidden_size", "head_dim", "num_hidden_layers"))
    if not config["tie_word_embeddings"] or config.get("attention_bias"):
        raise ValueError("Expected the tied-embedding, bias-free Qwen3 used in the study")
    attn = 2 * h * d * (config["num_attention_heads"] + config["num_key_value_heads"])
    mlp = 3 * h * config["intermediate_size"]
    vocab = config["vocab_size"] * h
    norms = (2*h + 2*d)*layers + h

    def storage(parameters, bits):
        return 2*parameters if bits == 16 else parameters*bits//8 + (parameters//128)*4

    embedding_bits = 16
    if mode.startswith("w4-emb"):
        embedding_bits = int(mode.removeprefix("w4-emb"))
        attn_bits = mlp_bits = 4
    elif mode == "w4-mlp-w8-attn":
        attn_bits, mlp_bits = 8, 4
    else:
        attn_bits = mlp_bits = 16 if mode == "bf16" else int(mode.removeprefix("w"))
    bit_counts = {}
    if mode != "bf16":
        for bits, number in ((attn_bits,4*layers),(mlp_bits,3*layers)):
            bit_counts[str(bits)] = bit_counts.get(str(bits),0) + number
    expected = {"weight_bytes": 2*norms + storage(vocab,embedding_bits) +
                                layers*(storage(attn,attn_bits) + storage(mlp,mlp_bits)),
                "packed_bit_counts": bit_counts, "packed_linear_count": sum(bit_counts.values()),
                "group_size": 128 if bit_counts else None}
    if embedding_bits != 16:
        expected.update(embedding_bits=embedding_bits, embedding_group_size=128, shared_embedding_output_head=True,
                        embedding_weight_bytes=storage(vocab,embedding_bits))
    return expected


def verified_block(folder, expected, gold, prompt_lengths, expected_ids):
    report, rows = load_run(folder)
    check_fields(report, expected, folder)
    if [r["id"] for r in rows] != expected_ids or report["panel_sha256"] != id_digest(expected_ids):
        raise ValueError(f"Unexpected sample panel in {folder}")
    for r in rows:
        source = gold[r["id"]]
        eq, intent, valid = scored(source, r["output"])
        check_fields(r, {"text": source["text"], "gold_intent": source["intent"], "gold_slots": source["slots"],
                         "exact": eq, "intent_correct": intent, "schema_valid": valid,
                         "input_tokens": prompt_lengths[r["id"]]}, f"{folder}/{r['id']}")
        if not (0 < r["output_tokens"] <= MAX_TOKENS and 0 < r["latency_ms"] < math.inf):
            raise ValueError(f"Invalid per-request timing or output length in {folder}")
    check_fields(report, counts(rows), folder)
    if report["weight_bytes"] <= 0 or report["peak_device_bytes"] < report["weight_bytes"]:
        raise ValueError(f"Invalid memory or tensor byte measurements in {folder}")
    return report, rows


def aggregate(blocks):
    rows = [r for _, block in blocks for r in block]
    reports = [s for s, _ in blocks]
    result = counts(rows)
    fixed = ("checkpoint", "checkpoint_files_sha256", "overlay", "overlay_sha256", "mode", "weight_bytes",
             "packed_bit_counts", "packages", "platform", "group_size", "tokenizer_files_sha256",
             "data_sha256", "ontology_sha256")
    reference = {k: reports[0][k] for k in fixed}
    for key in ("embedding_bits", "embedding_weight_bytes", "embedding_group_size", "shared_embedding_output_head"):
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
        "backend":"mlx", "seed":seed, "split":"validation", "samples":size, "warmup":3,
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
            training = read(ROOT / "results"/f"{record_name}-training.json")
            weights = checkpoint_hashes(checkpoint, training, check_disk=not partial)
            if checkpoint != ORIGINAL:
                if digest(data/"train.jsonl") != training["train_dataset_sha256"]:
                    raise ValueError(f"Wrong training split for {checkpoint.name}")
                fitted = {r["id"] for r in training["training_records"]}
                if fitted & gold.keys() or len(fitted) != len(training["training_records"]):
                    raise ValueError(f"Repeated or held-out training ID in {checkpoint.name}")
            start_at = start + block*size
            want = {**common_fields, **layout(read(checkpoint/"config.json"),mode), "mode":mode,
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
                fields = ("platform", "packages", "data_sha256", "tokenizer_files_sha256", "ontology_sha256")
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


def atomic_write(path, text):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp_name = tmp.name
    Path(tmp_name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Write summary.partial.json from completed prefixes; keep the full report")
    args = parser.parse_args()
    studies, runs = {}, {}
    for name in STUDIES:
        studies[name], runs[name] = summarize_study(name,args.partial)
    external_baselines(studies,runs)
    result = {
        "interim":args.partial,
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
    atomic_write(dest, json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False) + "\n")
    atomic_write(dest.with_suffix(".md"), markdown(result))
    for name, study in studies.items():
        print(name, study["completed_prefix_per_arm"], "Pareto", study["pareto"]["on_front"])
    print(dest)


if __name__ == "__main__":
    main()
