"""Native PyTorch/torchao BF16 and packed groupwise INT4 inference on Apple GPUs."""

import hashlib
import json
import os

from safetensors import safe_open

import torch
from torch import nn
from torchao.dtypes import AffineQuantizedTensor, TensorCoreTiledLayout
from torchao.quantization import Int4WeightOnlyConfig, quantize_
from transformers import Qwen3ForCausalLM


def physical_state_bytes(model):
    """Count distinct backing storages, including packed weights and group metadata."""
    sizes = {}

    def visit(tensor):
        if hasattr(tensor, "__tensor_flatten__"):
            names, _ = tensor.__tensor_flatten__()
            for name in names:
                visit(getattr(tensor, name))
        else:
            store = tensor.untyped_storage()
            sizes[(tensor.device, store._cdata)] = store.nbytes()

    for tensor in model.state_dict(keep_vars=True).values():
        visit(tensor)
    return sum(sizes.values())


def int4_config():
    return Int4WeightOnlyConfig(group_size=128, layout=TensorCoreTiledLayout(inner_k_tiles=8),
                                set_inductor_config=False)


def projection_buffers(layer):
    impl = layer.weight.tensor_impl
    return {"packed_weight": impl.packed_weight, "scale_and_zero": impl.scale_and_zero}


def projection_digest(layer):
    digest = hashlib.sha256()
    for tensor in projection_buffers(layer).values():
        digest.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def load_projection_overlay(layer, path):
    tensors = projection_buffers(layer)
    with safe_open(path, framework="pt", device="cpu") as artifact:
        metadata = artifact.metadata() or {}
        if metadata.get("base_projection_sha256") != projection_digest(layer):
            raise ValueError("Native torchao overlay does not match this packed base projection")
        if set(artifact.keys()) != set(tensors):
            raise ValueError("Unexpected tensor names in native torchao projection overlay")
        with torch.no_grad():
            for name, target in tensors.items():
                value = artifact.get_tensor(name)
                if value.shape != target.shape or value.dtype != target.dtype:
                    raise ValueError(f"Invalid overlay shape/dtype for {name}")
                target.copy_(value)


def quantize_projections(model, mode, keep_groups=()):
    if mode not in {"int4", "int4-mlp", "int4-sensitive"}:
        raise ValueError(f"Unsupported INT4 mode {mode!r}")

    def selected(module, name):
        if not isinstance(module, nn.Linear) or not name.startswith("model.layers."):
            return False
        if mode == "int4-mlp":
            return ".mlp." in name
        return name.rsplit(".", 1)[0] not in keep_groups

    quantize_(model, int4_config(), filter_fn=selected)


class Backend:
    # PyTorch 2.7.1's MPS allocator has current, but no resettable high-water mark.
    memory_method = "MPS peak allocation unavailable in PyTorch 2.7.1"

    def __init__(self, checkpoint: str, mode: str, overlay: str | None = None, mask_path=None):
        if mode not in {"bf16", "int4", "int4-mlp", "int4-sensitive"}:
            raise ValueError(f"Unknown torchao mode {mode!r}")
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is required")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Disable MPS CPU fallback when measuring native inference")
        for op in ("aten::_convert_weight_to_int4pack", "aten::_weight_int4pack_mm"):
            if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "MPS"):
                raise RuntimeError(f"No registered MPS kernel for {op}")
        self.model = Qwen3ForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("mps").eval()
        self.model.requires_grad_(False)
        keep_groups = set()
        if mode == "int4-sensitive":
            if mask_path is None:
                raise ValueError("Supply a train-derived sensitivity mask")
            with open(mask_path, encoding="utf-8") as f:
                mask = json.load(f)
            n = self.model.config.num_hidden_layers
            allowed = {f"model.layers.{i}.{g}" for i in range(n) for g in ("self_attn", "mlp")}
            names = mask["keep_groups"]
            keep_groups = set(names)
            if (mask.get("schema") != "torchao-mps-group-sensitivity-v1"
                or mask.get("num_hidden_layers") != n or not keep_groups < allowed
                or not keep_groups or len(keep_groups) != len(names)):
                raise ValueError("Invalid attention/MLP group mask for this checkpoint")
        elif mask_path is not None:
            raise ValueError("Only int4-sensitive accepts a mask")
        if mode != "bf16":
            quantize_projections(self.model, mode, keep_groups)
        self.quantized_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and isinstance(module.weight, AffineQuantizedTensor):
                impl = module.weight.tensor_impl
                if impl.packed_weight.device.type != "mps" or impl.packed_weight.dtype != torch.int32:
                    raise RuntimeError(f"{name} did not produce an MPS packed weight")
                if impl.scale_and_zero.device.type != "mps":
                    raise RuntimeError(f"{name} retained off-device group parameters")
                self.quantized_layers.append(name)
        expected_per_block = {"bf16": 0, "int4": 7, "int4-mlp": 3, "int4-sensitive": 7}[mode]
        kept = sum(4 if g.endswith(".self_attn") else 3 for g in keep_groups)
        if len(self.quantized_layers) != self.model.config.num_hidden_layers * expected_per_block - kept:
            raise ValueError("Unexpected Qwen3 quantized projection count")
        if overlay:
            if mode != "int4":
                raise ValueError("Recovery overlays require the native all-INT4 backbone")
            load_projection_overlay(self.model.model.layers[-1].mlp.down_proj, overlay)
        self.weight_bytes = physical_state_bytes(self.model)
        torch.mps.synchronize()
        torch.mps.empty_cache()

    @staticmethod
    def reset_peak_memory():
        torch.mps.synchronize()

    @staticmethod
    def peak_memory_bytes():
        torch.mps.synchronize()
        return None

    @torch.inference_mode()
    def generate(self, input_ids: list[int], max_new_tokens: int, eos_ids: set[int]) -> list[int]:
        if not input_ids or max_new_tokens < 0:
            raise ValueError("Provide a nonempty prompt and a nonnegative output limit")
        if max_new_tokens == 0:
            return []
        inputs = torch.tensor([input_ids], dtype=torch.long, device="mps")
        eos = sorted(eos_ids)
        result = self.model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
            eos_token_id=eos or None, pad_token_id=eos[0] if eos else 0,
            temperature=None, top_k=None, top_p=None, return_dict_in_generate=False,
        )
        return result[0, inputs.shape[1]:].tolist()
