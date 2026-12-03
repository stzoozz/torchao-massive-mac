# Qwen3-1.7B precision study

On an Apple M4 with 32 GiB unified memory, we compared the released model, BF16 LoRA task adaptation and packed MLX deployments on short English assistant requests. Strict correctness requires the right intent, every slot and a valid output schema.

The single-request protocol schedules 48 requests per dataset and measures warm, end-to-end P95 from raw input through decoded output. The batch-eight quality screen uses 192 additional development requests per dataset. Its 16 overlap checks are separate. Each accuracy column uses its own panel.

| Dataset | Deployment | Batch-eight correct | Δ vs tuned BF16, pp [95% interval] | Batch-one correct | Batch-one P95, s | Weight GB |
|---|---|---:|---:|---:|---:|---:|
| MASSIVE en-US | Released BF16 | 26/192 | — | 10/48 | 2.80 | 3.441 |
| MASSIVE en-US | Tuned BF16 | 108/192 | Reference | 34/48 | 2.95 | 3.441 |
| MASSIVE en-US | W8 | 112/192 | +2.1 [+0.0, +4.7] | 34/48 | 2.14 | 2.076 |
| MASSIVE en-US | W6 | 108/192 | +0.0 [-2.6, +2.6] | 34/48 | 2.00 | 1.724 |
| MASSIVE en-US | W4 | 99/192 | -4.7 [-10.4, +1.0] | 32/48 | 1.74 | 1.371 |
| MASSIVE en-US | W8 attention, W4 MLP | 110/192 | +1.0 [-3.1, +5.2] | 33/48 | 2.22 | 1.547 |
| MASSIVE en-US | W8 sensitive groups, W4 elsewhere | 106/192 | -1.0 [-5.7, +3.1] | 32/48 | 2.19 | 1.422 |
| MASSIVE en-US | W4 after ordinary recovery | 74/192 | -17.7 [-25.5, -10.4] | 25/48 | 2.01 | 1.371 |
| MASSIVE en-US | W4 after QAT | 74/192 | -17.7 [-25.5, -9.9] | 23/48 | 2.03 | 1.371 |
| MASSIVE en-US | W4 with W4 tied embedding | 96/192 | -6.2 [-12.0, -0.5] | 30/48 | 1.85 | 0.914 |
| SNIPS English | Released BF16 | 0/192 | — | 0/48 | 2.56 | 3.441 |
| SNIPS English | Tuned BF16 | 96/192 | Reference | 22/48 | 2.42 | 3.441 |
| SNIPS English | W8 | 94/192 | -1.0 [-4.2, +2.1] | 23/48 | 1.60 | 2.076 |
| SNIPS English | W4 | 51/192 | -23.4 [-30.2, -16.1] | 10/48 | 1.27 | 1.371 |
| SNIPS English | W4 with W4 tied embedding | 48/192 | -25.0 [-32.3, -17.7] | 11/48 | 0.96 | 0.914 |

MASSIVE en-US used 6,144 training requests, 768 updates and 4,980,736 trainable parameters. SNIPS English used 1,536 training requests, 192 updates and 3,735,552 trainable parameters.

Weight GB counts stored model tensors and packing metadata in decimal gigabytes. The accuracy intervals resample paired fresh requests 4,000 times. They describe request-sampling uncertainty on each dataset. Power, hardware and repeat-run timing variation require separate evaluation.

[Single-request measurements](summary.json) · [Batched quality measurements](extra/summary.json) · [MASSIVE training record](../massive-bf16-lora6144-training.json) · [SNIPS training record](../snips-bf16-lora1536-training.json)
