"""Export a measured MLX candidate and verify that it loads directly from disk."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model, save_model

from quantstudy.backends.mlx_precision import AdaptedBackend
from quantstudy.data.records import raw_jsonl
from quantstudy.evaluation.protocol import MAX_TOKENS, Prompt
from quantstudy.paths import ASSETS
from quantstudy.provenance import checkpoint_files, file_digest
from quantstudy.studies.design import OUT, STUDIES
from quantstudy.workload import PRECISION_INFERENCE_PATH


def export(study, arm, destination):
    checkpoint, mode, overlay = STUDIES[study][0][arm]
    block = OUT / study / "blocks" / f"0-{arm}"
    run = json.loads((block / "summary.json").read_text())
    if run.get("inference_path") != PRECISION_INFERENCE_PATH:
        raise ValueError(f"Export requires a trial measured with {PRECISION_INFERENCE_PATH}")
    if (mode == "bf16" or run["mode"] != mode or run["checkpoint_files_sha256"] != checkpoint_files(checkpoint)
            or run["overlay_sha256"] != (file_digest(overlay) if overlay else None)):
        raise ValueError("A measured packed candidate with matching source weights is required")
    model = AdaptedBackend(checkpoint, mode, overlay)
    if (model.weight_bytes != run["weight_bytes"]
            or getattr(model, "precision_mask_sha256", None) != run.get("precision_mask_sha256")):
        raise ValueError("Current candidate differs from measured deployment")
    quantization = {"bits": 4, "group_size": 128, "mode": "affine"}
    for name, layer in model.model.named_modules():
        if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            quantization[name] = {"bits": layer.bits, "group_size": layer.group_size, "mode": layer.mode}
    config = json.loads((checkpoint / "config.json").read_text())
    config["quantization"] = quantization
    config["quantization_config"] = quantization

    data = ASSETS / study.split("-")[0] / "work"
    examples = raw_jsonl(block / "requests.jsonl")[:3]
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "model"
        save_model(staging, model.model, donate_model=True)
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        for file in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt", "LICENSE"):
            shutil.copy2(checkpoint / file, staging / file)
        model.model, _ = load_model(staging, lazy=False)
        model.model.eval()
        params = dict(tree_flatten(model.model.parameters()))
        if sum(t.nbytes for t in params.values()) != run["weight_bytes"]:
            raise ValueError("Reloaded tensor bytes differ from the benchmark")
        prompt = Prompt(staging, json.loads((data / "ontology.json").read_text()))
        stop = json.loads((staging / "generation_config.json").read_text())["eos_token_id"]
        stop = {stop} if isinstance(stop, int) else set(stop)
        for row in examples:
            tokens = model.generate(prompt.encode(row["text"]), MAX_TOKENS, stop)
            if (prompt.tokenizer.decode(tokens, skip_special_tokens=True) != row["output"]
                    or len(tokens) != row["output_tokens"] or (tokens[-1] in stop) != row["reached_eos"]):
                raise ValueError(f"Packed reload failed to reproduce archived request {row['id']}")
        mx.synchronize()
        files = {p.name: p.stat().st_size for p in sorted(staging.iterdir()) if p.is_file()}
        evidence = {
            "study": study, "arm": arm, "inference_path": run["inference_path"],
            "source_checkpoint": checkpoint.name,
            "source_checkpoint_files_sha256": run["checkpoint_files_sha256"],
            "source_overlay_sha256": run["overlay_sha256"], "source_mask_sha256": run.get("precision_mask_sha256"),
            "packed_checkpoint_sha256": checkpoint_files(staging),
            "tokenizer_sha256": file_digest(staging / "tokenizer.json"),
            "tensor_bytes": run["weight_bytes"], "file_sizes": files, "complete_directory_bytes": sum(files.values()),
            "matched_scalar_request_ids": [r["id"] for r in examples],
        }
        staging.rename(destination)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("massive-strong", "snips-adapted"))
    parser.add_argument("arm")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.arm not in STUDIES[args.study][0]:
        parser.error("Unknown arm for this study")
    print(json.dumps(export(args.study, args.arm, args.destination), indent=2))
