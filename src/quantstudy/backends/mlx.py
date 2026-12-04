"""Local Qwen3 BF16 and groupwise affine INT4 inference on Apple Silicon."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def quantize_projections(model, mode="int4"):
    """Pack the seven decoder projections, or just the three MLP projections."""
    if mode not in {"int4", "int4-mlp"}:
        raise ValueError(f"Unknown quantization mode {mode!r}")

    def quantizable(name, module):
        if not isinstance(module, nn.Linear) or not name.startswith("model.layers."):
            return False
        return mode == "int4" or ".mlp." in name

    nn.quantize(
        model, bits=4, group_size=128, mode="affine",
        class_predicate=quantizable,
    )


class Backend:
    """Load the original HF weights directly. Inputs and outputs are token IDs."""

    def __init__(self, checkpoint: str, mode: str, overlay: str | None = None):
        if mode not in {"bf16", "int4", "int4-mlp"}:
            raise ValueError(f"Unknown MLX mode {mode!r}")
        path = Path(checkpoint)
        config = json.loads((path / "config.json").read_text())
        if config.get("model_type") != "qwen3" or any(
            config.get(k) for k in ("quantization", "quantization_config")
        ):
            raise ValueError("Expected an unquantized, dense Qwen3 checkpoint")
        mx.set_default_device(mx.gpu)
        self.model, _ = load_model(path, lazy=True)
        self.model.set_dtype(mx.bfloat16)
        self.model.eval()

        if mode != "bf16":
            quantize_projections(self.model, mode)
        if overlay:
            layer = self.model.model.layers[-1].mlp.down_proj
            if not isinstance(layer, nn.QuantizedLinear):
                raise ValueError("The recovery overlay requires a packed INT4 down projection")
            arrays = mx.load(str(overlay))
            if set(arrays) != {"weight", "scales", "biases"}:
                raise ValueError("Expected a packed down projection with weight, scales and biases")
            for key, arr in arrays.items():
                ref = getattr(layer, key)
                if arr.shape != ref.shape or arr.dtype != ref.dtype:
                    raise ValueError(f"Overlay {key} shape/dtype mismatch")
                setattr(layer, key, arr)
        mx.eval(self.model.parameters())
        mx.synchronize()
        self.quantized_layers = [
            name for name, module in self.model.named_modules()
            if isinstance(module, nn.QuantizedLinear)
        ]
        expected_per_block = {"bf16": 0, "int4": 7, "int4-mlp": 3}[mode]
        if len(self.quantized_layers) != expected_per_block * config["num_hidden_layers"]:
            raise ValueError("Unexpected Qwen3 decoder projection count")
        self.weight_bytes = sum(v.nbytes for _, v in tree_flatten(self.model.parameters()))
        mx.clear_cache()

    @staticmethod
    def reset_peak_memory():
        mx.synchronize()
        mx.reset_peak_memory()

    @staticmethod
    def peak_memory_bytes() -> int:
        mx.synchronize()
        return mx.get_peak_memory()

    def generate(self, input_ids: list[int], max_new_tokens: int, eos_ids: set[int]) -> list[int]:
        if not input_ids or max_new_tokens < 0:
            raise ValueError("Provide a nonempty prompt and a nonnegative output limit")
        tokens = mx.array([input_ids], dtype=mx.int32)
        cache = make_prompt_cache(self.model)
        generated = []
        for _ in range(max_new_tokens):
            logits = self.model(tokens, cache=cache)
            tokens = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
            token = tokens.item()
            generated.append(token)
            if token in eos_ids:
                break
        return generated
