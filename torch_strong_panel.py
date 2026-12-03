"""Time strong MASSIVE BF16 and quantized PyTorch models on the first 24 registered M4 requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_

from benchmark import DATA, ROOT, Prompt, raw_jsonl
from request_timing import measure_requests
from run_precision_study import STRONG, STUDIES
from torch_backend import Backend, physical_state_bytes
from workload import PRECISION_INFERENCE_PATH, stable_order


class NativeW8Linear(nn.Module):
    """torchao symmetric, per-output-channel codes consumed directly by ATen's packed kernel."""

    def __init__(self, layer):
        super().__init__()
        impl = layer.weight.tensor_impl
        codes = impl.int_data.contiguous()
        scales = impl.scale.flatten().contiguous()
        if (layer.bias is not None or codes.dtype != torch.int8 or scales.dtype != torch.bfloat16
                or codes.ndim != 2 or min(codes.shape) < 32 or any(n % 32 for n in codes.shape)
                or scales.numel() != codes.shape[0] or torch.count_nonzero(impl.zero_point).item()):
            raise ValueError("Expected bias-free, per-channel symmetric W8 and BF16 scales")
        self.register_buffer("weight", codes)
        self.register_buffer("scales", scales)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        output = torch.ops.aten._weight_int8pack_mm(flat, self.weight, self.scales)
        return output.reshape(*x.shape[:-1], self.weight.shape[0])


def probe_w8(device):
    # Check both PyTorch 2.7.1 MPS kernel branches (M < 12 and M >= 12).
    # This tiny floating-point oracle is outside model conversion and timing.
    rng = torch.Generator().manual_seed(121)
    codes = torch.randint(-127, 128, (64, 128), generator=rng, dtype=torch.int8)
    scales = (torch.rand(64, generator=rng)*0.01+0.001).to(torch.bfloat16)
    errors = {}
    for height in (1, 16):
        x = torch.randn(height, 128, generator=rng).to(torch.bfloat16)
        reference = (x.float() @ codes.float().T) * scales.float()
        observed = torch.ops.aten._weight_int8pack_mm(x.to(device), codes.to(device), scales.to(device))
        if observed.device.type != device.type:
            raise RuntimeError("Packed operator returned an off-device result")
        err = torch.linalg.vector_norm(observed.float().cpu()-reference) / torch.linalg.vector_norm(reference)
        if not torch.isfinite(err) or err.item() > 0.02:
            raise RuntimeError(f"W8 packed operator failed numerical preflight for M={height}, error={err.item()}")
        errors[str(height)] = err.item()
    return errors


class LastHeadBackend(Backend):
    def __init__(self, checkpoint, mode):
        super().__init__(str(checkpoint), "int4" if mode == "w4" else "bf16")
        self.probe = None
        if mode == "w8-native":
            if not torch._C._dispatch_has_kernel_for_dispatch_key("aten::_weight_int8pack_mm", "MPS"):
                raise RuntimeError("Installed PyTorch has no MPS W8 weight-only operator")
            self.probe = probe_w8(torch.device("mps"))
            def selected(layer, path):
                return isinstance(layer, nn.Linear) and path.startswith("model.layers.")
            quantize_(self.model, Int8WeightOnlyConfig(set_inductor_config=False), filter_fn=selected)
            for name, layer in list(self.model.named_modules()):
                if selected(layer, name):
                    packed = NativeW8Linear(layer)
                    if packed.weight.device.type != "mps" or packed.scales.device.type != "mps":
                        raise RuntimeError(f"{name} retained off-device packed weights")
                    parent, field = name.rsplit(".",1)
                    setattr(self.model.get_submodule(parent), field, packed)
                    self.quantized_layers.append(name)
            if len(self.quantized_layers) != 196:
                raise ValueError("Expected 196 native W8 decoder projections")
            self.weight_bytes = physical_state_bytes(self.model)
            torch.mps.synchronize()
            torch.mps.empty_cache()

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, eos_ids):
        if not input_ids or max_new_tokens < 0:
            raise ValueError("Invalid generation bounds")
        if max_new_tokens == 0:
            return []
        ids = torch.tensor([input_ids], dtype=torch.long, device=self.model.device)
        stops = sorted(eos_ids)
        result = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
            eos_token_id=stops or None, pad_token_id=stops[0] if stops else 0,
            temperature=None, top_k=None, top_p=None, return_dict_in_generate=False,
            logits_to_keep=1,
        )
        return result[0, ids.shape[1]:].tolist()


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bf16", "w4", "w8-native"), required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("Run with PYTORCH_ENABLE_MPS_FALLBACK=0")
    out = args.out or ROOT/"results/precision-study/torch-strong24"/args.mode
    if out.exists():
        parser.error(f"Use a new output path: {out}")

    fit = json.loads((ROOT/"results"/f"{STRONG.name}-training.json").read_text())
    hashes = {p.name: digest(p) for p in STRONG.glob("model*.safetensors")}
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
        "checkpoint_files_sha256":{"config.json":digest(STRONG/"config.json"), **hashes},
        "data_sha256":digest(DATA/"validation.jsonl"), "ontology_sha256":digest(DATA/"ontology.json"),
        "tokenizer_files_sha256":{p:digest(STRONG/p) for p in ("tokenizer.json","tokenizer_config.json","generation_config.json")},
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
