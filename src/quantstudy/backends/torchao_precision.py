"""torchao inference on MPS with last-token projection and native packed W8 kernels."""

import torch
from torch import nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_

from quantstudy.backends.torchao import Backend, physical_state_bytes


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
