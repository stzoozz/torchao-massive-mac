"""Check the provenance, storage layout and per-request records of precision trials."""

import hashlib
import json
import math
from functools import cache

from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt, percentile, scored
from quantstudy.evaluation.runs import load_run
from quantstudy.paths import ASSETS, RESULTS
from quantstudy.provenance import file_digest
from quantstudy.studies.design import ORIGINAL, OUT
from quantstudy.workload import stable_order, target_answer


@cache
def digest(path):
    return file_digest(path)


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


def layout(config, mode, high_precision=()):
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
    if mode == "w4-selected-w8":
        allowed = {f"model.layers.{i}.{g}" for i in range(layers) for g in ("mlp","self_attn")}
        if len(set(high_precision)) != 8 or not set(high_precision).issubset(allowed):
            raise ValueError("Need eight unique decoder groups for the W4/W8 selected layout")
        attn_bits = mlp_bits = 4
    elif mode.startswith("w4-emb"):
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
    if mode == "w4-selected-w8":
        a = sum(g.endswith(".self_attn") for g in high_precision)
        m = len(high_precision)-a
        n8 = 4*a + 3*m
        expected["weight_bytes"] += a*(storage(attn,8)-storage(attn,4)) + m*(storage(mlp,8)-storage(mlp,4))
        expected["packed_bit_counts"] = {"4":7*layers-n8, "8":n8}
    if embedding_bits != 16:
        expected.update(embedding_bits=embedding_bits, embedding_group_size=128, shared_embedding_output_head=True,
                        embedding_weight_bytes=storage(vocab,embedding_bits))
    return expected


def expected_layout(checkpoint, mode, checkpoint_hashes):
    cfg = read(checkpoint/"config.json")
    if mode != "w4-selected-w8":
        return layout(cfg,mode)
    mask_path = OUT/"strong-mixed-mask.json"
    mask = read(mask_path)
    data = ASSETS/"massive"/"work"
    train_path = data/"train.jsonl"
    bf_record = RESULTS / f"{checkpoint.name}-training.json"
    recovery = OUT/"strong-w4-training.json"
    adapted, recovered = read(bf_record), read(recovery)
    param_hashes = {k:v for k,v in checkpoint_hashes.items() if k.endswith(".safetensors")}
    if param_hashes != adapted["model_sha256"] or param_hashes != recovered["source_adapted_weight_sha256"]:
        raise ValueError("Mask calibration exclusion ledgers belong to a different model")
    excluded = {r["id"] for r in adapted["training_records"]} | {r["id"] for r in recovered["training_records_in_order"]}
    train = {r["id"]:r for r in raw_jsonl(train_path)}
    ids = stable_order(train.keys()-excluded,"mlx-massive-strong-group-calibration/v1")[:16]
    tokenize = Prompt(ORIGINAL,read(data/"ontology.json")).tokenizer
    positions = sum(len(tokenize.encode(target_answer(train[i]),add_special_tokens=False).ids)+1 for i in ids)
    ranks = mask["rankings"]
    names = [r["group"] for r in ranks]
    allowed = {f"model.layers.{i}.{g}" for i in range(cfg["num_hidden_layers"]) for g in ("self_attn","mlp")}
    if len(ranks) != 56 or set(names) != allowed or ranks != sorted(ranks,key=lambda r:(-r["relative_squared_error"],r["group"])):
        raise ValueError("Invalid mixed precision group ranking")
    for row in ranks:
        diff, energy, ratio = (row[k] for k in ("squared_error","reference_energy","relative_squared_error"))
        if not (math.isfinite(diff) and math.isfinite(energy) and diff >= 0 and energy > 0 and ratio == diff/energy):
            raise ValueError("Invalid local-error measurement in precision mask")
    check_fields(mask,{"schema":"mlx-w4-sublayer-relative-error-v1","checkpoint":checkpoint.name,
                       "checkpoint_files_sha256":checkpoint_hashes,"training_ids":ids,
                       "training_file_sha256":digest(train_path), "distinct_excluded_ids":len(excluded),
                       "excluded_training_ledgers_sha256":{p.name:digest(p) for p in (bf_record,recovery)},
                       "answer_prediction_positions":positions, "keep_groups":names[:8]},mask_path)
    return {**layout(cfg,mode,names[:8]), "precision_mask_sha256":digest(mask_path)}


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
