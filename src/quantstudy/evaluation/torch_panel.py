"""Time strong MASSIVE BF16 and quantized PyTorch models on the first 24 registered M4 requests."""
import argparse
import json
import os
from pathlib import Path

from quantstudy.backends.torchao_precision import LastHeadBackend
from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import Prompt
from quantstudy.evaluation.timing import measure_requests
from quantstudy.paths import DATA, RESULTS
from quantstudy.provenance import file_digest
from quantstudy.studies.design import STRONG, STUDIES
from quantstudy.workload import PRECISION_INFERENCE_PATH, stable_order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bf16", "w4", "w8-native"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Run with PYTORCH_ENABLE_MPS_FALLBACK=0")
    out = args.out or RESULTS / "precision-study/torch-strong24"/args.mode
    if out.exists():
        parser.error(f"Use a new output path: {out}")

    fit = json.loads((RESULTS / f"{STRONG.name}-training.json").read_text())
    hashes = {p.name: file_digest(p) for p in STRONG.glob("model*.safetensors")}
    if not hashes or hashes != fit["model_sha256"] or len(fit["training_records"])!=6144:
        raise ValueError("Expected the pinned 6,144-example BF16 MASSIVE reference")
    records = raw_jsonl(DATA/"validation.jsonl")
    by_id = {r["id"]:r for r in records}
    if len(by_id)!=len(records):
        raise ValueError("Duplicate validation IDs")
    _, seed, offset, _, count = STUDIES["massive-strong"]
    ordered = stable_order(by_id, seed)
    panel = ordered[offset:offset+count]
    warm = ordered[-3:]
    if count != 24 or len(panel)!=24 or set(panel)&set(warm):
        raise ValueError("Expected a disjoint 24-request strong MASSIVE panel")
    prompt = Prompt(STRONG, json.loads((DATA/"ontology.json").read_text()))
    eos = json.loads((STRONG/"generation_config.json").read_text())["eos_token_id"]
    model = LastHeadBackend(STRONG, args.mode)
    # Check the actual vocabulary head input on the first multi-token warmup.
    # Remove the hook after this first call so the measured requests use the normal path.
    def check_head(module, inputs):
        if inputs[0].shape[1] != 1:
            raise RuntimeError("Prefill evaluated the vocabulary head at more than one position")
        hook.remove()
    hook = model.model.lm_head.register_forward_pre_hook(check_head)
    metadata = {
        "backend":"torch", "mode":args.mode, "dataset":"MASSIVE en-US", "split":"validation",
        "seed":seed, "offset":offset, "warmup_ids":warm, "inference_path":PRECISION_INFERENCE_PATH,
        "mps_fallback":False, "checkpoint":STRONG.name,
        "checkpoint_files_sha256":{"config.json":file_digest(STRONG/"config.json"), **hashes},
        "data_sha256":file_digest(DATA/"validation.jsonl"), "ontology_sha256":file_digest(DATA/"ontology.json"),
        "tokenizer_files_sha256":{p:file_digest(STRONG/p) for p in ("tokenizer.json","tokenizer_config.json","generation_config.json")},
        "w8_native_probe_relative_error":model.probe,
        "weight_layout":{"bf16":"BF16", "w4":"torchao tiled INT4, group 128",
                         "w8-native":"torchao symmetric per-channel INT8, ATen native weight-int8pack-mm"}[args.mode],
    }
    out.mkdir(parents=True)
    result = measure_requests(model, prompt, {eos} if isinstance(eos,int) else set(eos),
                              by_id, warm, panel, out, metadata)
    print(json.dumps({k:result[k] for k in ("samples","exact","weight_bytes","p95_ms")}), flush=True)


if __name__=="__main__":
    main()
