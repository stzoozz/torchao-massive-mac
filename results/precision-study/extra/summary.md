# Extended accuracy screen

Batch-eight free generation on 192 fresh Work-dev requests per dataset. The separate 16-request overlap checks decoded UTF-8 output equality and strict-score agreement against batch-one inference with identical checkpoint and precision. Batch-dependent outputs can differ. Read latency only from the separate timed, single-request study.

Pointwise 95% percentile intervals from 4,000 paired request bootstrap resamples (seed 17) on the fresh panel. The 16 overlap requests are excluded from these estimates.

## massive-strong

| Arm | Strict correct | With gold slots | Intent | Valid schema | Mean output tokens | Same output on scalar overlap | Same strict score on scalar overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| adapted-bf16 | 108/192 | 75/137 | 155/192 | 192/192 | 20.5 | 16/16 | 16/16 |
| adapted-w8 | 112/192 | 78/137 | 156/192 | 192/192 | 20.3 | 15/16 | 16/16 |
| adapted-w6 | 108/192 | 77/137 | 155/192 | 192/192 | 20.7 | 16/16 | 16/16 |
| adapted-w4 | 99/192 | 63/137 | 149/192 | 188/192 | 19.4 | 16/16 | 16/16 |
| original-bf16 | 26/192 | 1/137 | 109/192 | 181/192 | 16.1 | 16/16 | 16/16 |
| adapted-mixed | 110/192 | 73/137 | 155/192 | 192/192 | 20.2 | 15/16 | 16/16 |
| adapted-w4-control | 74/192 | 40/137 | 147/192 | 192/192 | 17.6 | 16/16 | 16/16 |
| adapted-w4-qat | 74/192 | 41/137 | 147/192 | 192/192 | 17.1 | 16/16 | 16/16 |
| adapted-w4-emb4 | 96/192 | 62/137 | 148/192 | 183/192 | 19.4 | 16/16 | 16/16 |
| adapted-selected | 106/192 | 69/137 | 152/192 | 190/192 | 19.2 | 15/16 | 16/16 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Regained / lost |
|---|---:|---:|---:|
| adapted-bf16 → adapted-w8 | 192 | +2.08 [+0.00, +4.69] | 5 / 1 |
| adapted-bf16 → adapted-w6 | 192 | +0.00 [-2.60, +2.60] | 3 / 3 |
| adapted-bf16 → adapted-w4 | 192 | -4.69 [-10.42, +1.04] | 11 / 20 |
| adapted-bf16 → adapted-mixed | 192 | +1.04 [-3.12, +5.21] | 10 / 8 |
| adapted-bf16 → adapted-w4-control | 192 | -17.71 [-25.52, -10.42] | 14 / 48 |
| adapted-bf16 → adapted-w4-qat | 192 | -17.71 [-25.52, -9.90] | 15 / 49 |
| adapted-bf16 → adapted-w4-emb4 | 192 | -6.25 [-11.98, -0.52] | 10 / 22 |
| adapted-bf16 → adapted-selected | 192 | -1.04 [-5.73, +3.12] | 9 / 11 |
| original-bf16 → adapted-bf16 | 192 | +42.71 [+35.42, +50.00] | 86 / 4 |
| original-bf16 → adapted-w4 | 192 | +38.02 [+30.73, +44.79] | 75 / 2 |
| adapted-w4 → adapted-w4-qat | 192 | -13.02 [-20.83, -5.21] | 16 / 41 |
| adapted-w4-control → adapted-w4-qat | 192 | +0.00 [-2.08, +2.08] | 2 / 2 |
| adapted-w4 → adapted-w4-control | 192 | -13.02 [-20.31, -5.73] | 15 / 40 |

## snips-adapted

| Arm | Strict correct | With gold slots | Intent | Valid schema | Mean output tokens | Same output on scalar overlap | Same strict score on scalar overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| original-bf16 | 0/192 | 0/192 | 176/192 | 149/192 | 23.6 | 15/16 | 16/16 |
| adapted-bf16 | 96/192 | 96/192 | 186/192 | 191/192 | 36.8 | 16/16 | 16/16 |
| adapted-w8 | 94/192 | 94/192 | 186/192 | 191/192 | 37.0 | 16/16 | 16/16 |
| adapted-w4 | 51/192 | 51/192 | 186/192 | 192/192 | 35.4 | 15/16 | 16/16 |
| adapted-w4-emb4 | 48/192 | 48/192 | 185/192 | 190/192 | 36.3 | 15/16 | 16/16 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Regained / lost |
|---|---:|---:|---:|
| adapted-bf16 → adapted-w8 | 192 | -1.04 [-4.17, +2.08] | 4 / 6 |
| adapted-bf16 → adapted-w4 | 192 | -23.44 [-30.21, -16.15] | 7 / 52 |
| adapted-bf16 → adapted-w4-emb4 | 192 | -25.00 [-32.29, -17.71] | 7 / 55 |
| original-bf16 → adapted-bf16 | 192 | +50.00 [+42.71, +56.77] | 96 / 0 |
| original-bf16 → adapted-w4 | 192 | +26.56 [+20.31, +32.81] | 51 / 0 |
