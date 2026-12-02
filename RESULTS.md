# Apple M4 measurements

Batch and concurrency are one. Real request latency includes prompt formatting, tokenization, prefill, decode to EOS or 192 tokens, and text decoding. GB is decimal. Peak active Metal allocation is available for MLX. The exploratory panel uses four warm-ups and one measured pass per arm. Confirmation rotates arm order across four 24-request blocks, each with four separate warm-ups per arm.

## 64 exploratory Work-dev requests

| Run | Strict exact | Valid schema | Correct intent¹ | Packed linears | Model GB | Metal peak GB | P50 ms | P95 ms | Mean output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [torch-bf16-dev64](results/torch-bf16-dev64/summary.json) | 11/64 | 62/64 | 35/64 | 0 | 3.441 | — | 1441 | 2073 | 17.0 |
| [torch-int4-dev64](results/torch-int4-dev64/summary.json) | 4/64 | 48/64 | 10/64 | 196 | 1.371 | — | 4390 | 12954 | 39.0 |
| [torch-int4-mlp-dev64](results/torch-int4-mlp-dev64/summary.json) | 4/64 | 49/64 | 25/64 | 84 | 1.889 | — | 4248 | 9141 | 37.7 |
| [torch-control-dev64](results/torch-control-dev64/summary.json) | 7/64 | 63/64 | 28/64 | 196 | 1.371 | — | 3937 | 4072 | 10.8 |
| [torch-qat-dev64](results/torch-qat-dev64/summary.json) | 7/64 | 63/64 | 27/64 | 196 | 1.371 | — | 4098 | 4241 | 10.8 |
| [mlx-bf16-dev64](results/mlx-bf16-dev64/summary.json) | 10/64 | 63/64 | 32/64 | 0 | 3.441 | 3.88 | 1082 | 1616 | 16.9 |
| [mlx-int4-dev64](results/mlx-int4-dev64/summary.json) | 2/64 | 7/64 | 29/64 | 196 | 1.371 | 2.18 | 1132 | 3786 | 42.9 |
| [mlx-int4-mlp-dev64](results/mlx-int4-mlp-dev64/summary.json) | 5/64 | 64/64 | 33/64 | 84 | 1.889 | 2.53 | 1544 | 2642 | 47.1 |
| [mlx-control-dev64](results/mlx-control-dev64/summary.json) | 10/64 | 60/64 | 29/64 | 196 | 1.371 | 2.18 | 1032 | 1804 | 21.9 |
| [mlx-qat-dev64](results/mlx-qat-dev64/summary.json) | 11/64 | 63/64 | 30/64 | 196 | 1.371 | 2.18 | 1006 | 1317 | 16.3 |

¹ Diagnostic intent accuracy reads the label independently of whether the slots field has a valid shape. The strict score requires correct intent and every slot in a valid JSON schema.

| Paired comparison | Regained | Lost | Difference, pp | Paired bootstrap 95% interval, pp | P95 speed ratio² | Paired request 95% interval for ratio |
|---|---:|---:|---:|---:|---:|---:|
| torch bf16 → int4 | 1 | 8 | -10.94 | [-20.31, -3.12] | 0.16× | [0.12, 0.62] |
| torch bf16 → int4-mlp | 0 | 7 | -10.94 | [-18.75, -4.69] | 0.23× | [0.15, 0.77] |
| torch bf16 → control | 3 | 7 | -6.25 | [-15.62, +3.12] | 0.51× | [0.39, 1.36] |
| torch int4 → control | 6 | 3 | +4.69 | [-4.69, +14.06] | 3.18× | [2.00, 3.36] |
| torch bf16 → qat | 3 | 7 | -6.25 | [-15.62, +3.12] | 0.49× | [0.35, 1.30] |
| torch int4 → qat | 6 | 3 | +4.69 | [-4.69, +14.06] | 3.05× | [1.89, 3.23] |
| torch control → qat | 0 | 0 | +0.00 | [+0.00, +0.00] | 0.96× | [0.90, 0.97] |
| mlx bf16 → int4 | 0 | 8 | -12.50 | [-20.31, -4.69] | 0.43× | [0.30, 2.25] |
| mlx bf16 → int4-mlp | 3 | 8 | -7.81 | [-18.75, +1.56] | 0.61× | [0.40, 1.48] |
| mlx bf16 → control | 3 | 3 | +0.00 | [-7.81, +7.81] | 0.90× | [0.30, 2.40] |
| mlx int4 → control | 8 | 0 | +12.50 | [+4.69, +20.31] | 2.10× | [0.40, 2.95] |
| mlx bf16 → qat | 4 | 3 | +1.56 | [-6.25, +9.38] | 1.23× | [0.82, 2.96] |
| mlx int4 → qat | 10 | 1 | +14.06 | [+4.69, +23.44] | 2.88× | [1.09, 3.20] |
| mlx control → qat | 2 | 1 | +1.56 | [-3.12, +6.25] | 1.37× | [1.03, 2.80] |

² Reference P95 divided by candidate P95. Values above one indicate lower candidate latency. Intervals describe request-sampling uncertainty on this machine. The timing bootstrap pairs requests within each observed block and does not capture repeat-run, power-state or device variance. When no strict outcomes change, the accuracy bootstrap gives a degenerate interval and cannot establish population equivalence.

## Recovery budget

Both arms optimize answer-token cross-entropy on the same training utterances. The control updates the final MLP output projection in BF16 and packs it afterward. QAT uses a packed INT4 forward and a straight-through gradient on that projection. The remaining 195 decoder projections stay frozen and packed.

| Backend | Steps per arm | Examples | Task tokens per arm | Supervised tokens per arm | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| [mlx](results/mlx-recovery-training.json) | 96 | 48 | 49,836 | 1,938 | 12,582,912 |
| [torch](results/torch-recovery-training.json) | 96 | 48 | 49,836 | 1,938 | 12,582,912 |

| Backend | Training forward | First pass answer CE | Second pass answer CE | Train and export, seconds |
|---|---|---:|---:|---:|
| mlx | control | 1.244 | 0.435 | 5.2 |
| mlx | qat | 1.238 | 0.434 | 5.0 |
| torch | control | 0.771 | 0.367 | 7.7 |
| torch | qat | 0.782 | 0.369 | 8.0 |

