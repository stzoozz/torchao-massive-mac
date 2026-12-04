"""Checkpoint paths, precision recipes and predetermined evaluation panels."""

from quantstudy.paths import ASSETS, CHECKPOINT, RESULTS

OUT = RESULTS / "precision-study"
ORIGINAL = CHECKPOINT
FUSED = ASSETS / "massive-bf16-lora768"
RECOVERY = ASSETS / "massive-adapted-w4-recovery"
STRONG = ASSETS / "massive-bf16-lora6144"
STRONG_RECOVERY = ASSETS / "massive-strong-w4-recovery"
SNIPS_FUSED = ASSETS / "snips-bf16-lora1536"

# Order and evaluation IDs chosen before running any of these trials.
MASSIVE_ARMS = {
    "adapted-bf16": (FUSED, "bf16", None),
    "adapted-w8": (FUSED, "w8", None),
    "adapted-w6": (FUSED, "w6", None),
    "adapted-w4": (FUSED, "w4", None),
    "original-bf16": (ORIGINAL, "bf16", None),
    "adapted-mixed": (FUSED, "w4-mlp-w8-attn", None),
    "adapted-w4-control": (FUSED, "w4", RECOVERY / "control.safetensors"),
    "adapted-w4-qat": (FUSED, "w4", RECOVERY / "qat.safetensors"),
    "adapted-w4-emb8": (FUSED, "w4-emb8", None),
    "adapted-w4-emb4": (FUSED, "w4-emb4", None),
}
SNIPS_ARMS = {f"original-{mode}": (ORIGINAL, mode, None) for mode in ("bf16", "w8", "w4")}
STRONG_ARMS = {
    name: (STRONG if ckpt == FUSED else ckpt, mode, STRONG_RECOVERY / overlay.name if overlay else None)
    for name, (ckpt, mode, overlay) in MASSIVE_ARMS.items()
    if name not in {"adapted-w4-emb8"}
}
STRONG_ARMS["adapted-selected"] = (STRONG, "w4-selected-w8", None)
SNIPS_ADAPTED_ARMS = {
    f"adapted-{mode}": (SNIPS_FUSED, mode, None) for mode in ("bf16", "w8", "w4", "w4-emb4")
}
STUDIES = {
    "massive": (MASSIVE_ARMS, "local-m4/work-dev/v1", 160, 4, 24),
    "massive-strong": (STRONG_ARMS, "local-m4/work-dev/v1", 256, 2, 24),
    "snips": (SNIPS_ARMS, "local-m4/snips-work-dev/v1", 0, 3, 16),
    "snips-adapted": (SNIPS_ADAPTED_ARMS, "local-m4/snips-work-dev/v1", 0, 3, 16),
}
