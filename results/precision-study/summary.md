# Precision measurements

Nearest-rank P95 across all included raw-text-to-decoded-output requests, after three excluded warmups per block.

Pointwise 95% percentile bootstrap intervals from 4,000 paired request resamples stratified by block, seeded at 17. They quantify request-sampling uncertainty; delay drift, machine variation and selection over multiple candidates are outside these intervals.

On a shared request panel, maximize strict exact accuracy and minimize model tensor bytes and P95. Another arm dominates if it is at least as good on all three and strictly better on one. Pareto membership describes observed point estimates.

## massive

| Arm | Strict correct | Correct with gold slots | Intent | Valid JSON schema | Weight GB | Peak GB | P50 ms | P95 ms | Output tokens per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adapted-bf16 | 25/96 | 18/65 | 65/96 | 96/96 | 3.441 | 3.753 | 1604 | 2219 | 21.5 |
| adapted-w8 | 24/96 | 16/65 | 65/96 | 96/96 | 2.076 | 2.635 | 1332 | 1768 | 21.1 |
| adapted-w6 | 14/96 | 14/65 | 62/96 | 96/96 | 1.724 | 2.332 | 1362 | 1789 | 23.5 |
| adapted-w4 | 25/96 | 9/65 | 60/96 | 94/96 | 1.371 | 2.039 | 1039 | 1331 | 15.0 |
| original-bf16 | 16/96 | 1/65 | 44/96 | 91/96 | 3.441 | 3.753 | 1302 | 2348 | 17.0 |
| adapted-mixed | 28/96 | 11/65 | 66/96 | 96/96 | 1.547 | 2.181 | 1062 | 1351 | 16.4 |
| adapted-w4-control | 16/96 | 6/65 | 42/96 | 95/96 | 1.371 | 2.039 | 1130 | 1556 | 21.3 |
| adapted-w4-qat | 17/96 | 7/65 | 46/96 | 96/96 | 1.371 | 2.039 | 1160 | 1625 | 20.9 |
| adapted-w4-emb8 | 26/96 | 9/65 | 61/96 | 94/96 | 1.070 | 1.737 | 983 | 1234 | 15.1 |
| adapted-w4-emb4 | 19/96 | 5/65 | 61/96 | 91/96 | 0.914 | 1.582 | 963 | 1199 | 15.6 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Gained / lost | P95 speedup [95%] | Weights saved |
|---|---:|---:|---:|---:|---:|
| adapted-bf16 → adapted-w8 | 96 | -1.04 [-5.21, +3.12] | 2 / 3 | 1.25× [1.22, 1.30] | 39.7% |
| adapted-bf16 → adapted-w6 | 96 | -11.46 [-18.75, -4.17] | 2 / 13 | 1.24× [1.10, 1.38] | 49.9% |
| adapted-bf16 → adapted-w4 | 96 | +0.00 [-10.42, +10.42] | 12 / 12 | 1.67× [1.56, 1.82] | 60.2% |
| adapted-bf16 → original-bf16 | 96 | -9.38 [-20.83, +2.08] | 11 / 20 | 0.94× [0.72, 1.20] | 0.0% |
| adapted-bf16 → adapted-mixed | 96 | +3.12 [-6.25, +12.50] | 13 / 10 | 1.64× [1.48, 1.73] | 55.0% |
| adapted-bf16 → adapted-w4-control | 96 | -9.38 [-18.75, +0.00] | 6 / 15 | 1.43× [1.25, 1.58] | 60.2% |
| adapted-bf16 → adapted-w4-qat | 96 | -8.33 [-17.71, +1.04] | 6 / 14 | 1.37× [1.29, 1.53] | 60.2% |
| adapted-bf16 → adapted-w4-emb8 | 96 | +1.04 [-9.38, +11.46] | 13 / 12 | 1.80× [1.64, 2.01] | 68.9% |
| adapted-bf16 → adapted-w4-emb4 | 96 | -6.25 [-15.62, +3.12] | 8 / 14 | 1.85× [1.73, 2.00] | 73.4% |
| original-bf16 → adapted-bf16 | 96 | +9.38 [-2.08, +20.83] | 20 / 11 | 1.06× [0.83, 1.38] | 0.0% |
| adapted-w4 → adapted-w4-qat | 96 | -8.33 [-17.71, +1.04] | 7 / 15 | 0.82× [0.77, 0.92] | 0.0% |
| adapted-w4-control → adapted-w4-qat | 96 | +1.04 [-2.08, +4.17] | 2 / 1 | 0.96× [0.87, 1.12] | 0.0% |

On the observed frontier over 96 paired requests: adapted-mixed, adapted-w4-emb8, adapted-w4-emb4.

Decoder-only frontier: adapted-w4, adapted-mixed.

## massive-strong

| Arm | Strict correct | Correct with gold slots | Intent | Valid JSON schema | Weight GB | Peak GB | P50 ms | P95 ms | Output tokens per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adapted-bf16 | 34/48 | 19/30 | 43/48 | 48/48 | 3.441 | 3.753 | 1616 | 2945 | 20.4 |
| adapted-w8 | 34/48 | 19/30 | 43/48 | 48/48 | 2.076 | 2.635 | 1369 | 2143 | 20.4 |
| adapted-w6 | 34/48 | 19/30 | 42/48 | 48/48 | 1.724 | 2.332 | 1288 | 1996 | 20.3 |
| adapted-w4 | 32/48 | 16/30 | 44/48 | 48/48 | 1.371 | 2.039 | 1268 | 1738 | 19.7 |
| original-bf16 | 10/48 | 1/30 | 28/48 | 44/48 | 3.441 | 3.753 | 1830 | 2803 | 16.3 |
| adapted-mixed | 33/48 | 18/30 | 43/48 | 48/48 | 1.547 | 2.181 | 1796 | 2225 | 20.5 |
| adapted-w4-control | 25/48 | 10/30 | 42/48 | 48/48 | 1.371 | 2.039 | 1666 | 2009 | 17.5 |
| adapted-w4-qat | 23/48 | 9/30 | 40/48 | 48/48 | 1.371 | 2.039 | 1657 | 2031 | 17.8 |
| adapted-w4-emb4 | 30/48 | 16/30 | 42/48 | 48/48 | 0.914 | 1.582 | 1599 | 1854 | 20.1 |
| adapted-selected | 32/48 | 16/30 | 44/48 | 48/48 | 1.422 | 2.064 | 1767 | 2190 | 19.7 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Gained / lost | P95 speedup [95%] | Weights saved |
|---|---:|---:|---:|---:|---:|
| adapted-bf16 → adapted-w8 | 48 | +0.00 [+0.00, +0.00] | 0 / 0 | 1.37× [1.25, 1.38] | 39.7% |
| adapted-bf16 → adapted-w6 | 48 | +0.00 [+0.00, +0.00] | 0 / 0 | 1.48× [1.36, 1.48] | 49.9% |
| adapted-bf16 → adapted-w4 | 48 | -4.17 [-14.58, +6.25] | 2 / 4 | 1.69× [1.46, 1.88] | 60.2% |
| adapted-bf16 → original-bf16 | 48 | -50.00 [-64.58, -35.42] | 0 / 24 | 1.05× [0.80, 1.28] | 0.0% |
| adapted-bf16 → adapted-mixed | 48 | -2.08 [-10.42, +6.25] | 2 / 3 | 1.32× [1.09, 1.36] | 55.0% |
| adapted-bf16 → adapted-w4-control | 48 | -18.75 [-33.33, -4.17] | 3 / 12 | 1.47× [1.17, 1.58] | 60.2% |
| adapted-bf16 → adapted-w4-qat | 48 | -22.92 [-39.58, -8.33] | 3 / 14 | 1.45× [1.17, 1.58] | 60.2% |
| adapted-bf16 → adapted-w4-emb4 | 48 | -8.33 [-20.83, +2.08] | 2 / 6 | 1.59× [1.29, 1.62] | 73.4% |
| adapted-bf16 → adapted-selected | 48 | -4.17 [-12.50, +2.08] | 1 / 3 | 1.34× [1.11, 1.42] | 58.7% |
| original-bf16 → adapted-bf16 | 48 | +50.00 [+35.42, +64.58] | 24 / 0 | 0.95× [0.78, 1.24] | 0.0% |
| adapted-w4 → adapted-w4-qat | 48 | -18.75 [-33.33, -4.17] | 3 / 12 | 0.86× [0.76, 0.95] | 0.0% |
| adapted-w4-control → adapted-w4-qat | 48 | -4.17 [-10.42, +0.00] | 0 / 2 | 0.99× [0.96, 1.05] | 0.0% |

On the observed frontier over 48 paired requests: adapted-w6, adapted-w4, adapted-mixed, adapted-w4-emb4.

Decoder-only frontier: adapted-w6, adapted-w4, adapted-mixed.

## snips

| Arm | Strict correct | Correct with gold slots | Intent | Valid JSON schema | Weight GB | Peak GB | P50 ms | P95 ms | Output tokens per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original-bf16 | 0/48 | 0/48 | 47/48 | 37/48 | 3.441 | 3.641 | 927 | 2558 | 23.6 |
| original-w8 | 0/48 | 0/48 | 47/48 | 33/48 | 2.076 | 2.485 | 784 | 1681 | 23.3 |
| original-w4 | 0/48 | 0/48 | 41/48 | 1/48 | 1.371 | 1.794 | 1157 | 3684 | 58.5 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Gained / lost | P95 speedup [95%] | Weights saved |
|---|---:|---:|---:|---:|---:|
| original-bf16 → original-w8 | 48 | +0.00 [+0.00, +0.00] | 0 / 0 | 1.52× [1.28, 2.08] | 39.7% |
| original-bf16 → original-w4 | 48 | +0.00 [+0.00, +0.00] | 0 / 0 | 0.69× [0.57, 1.46] | 60.2% |

On the observed frontier over 48 paired requests: original-w8, original-w4.

Decoder-only frontier: original-w8, original-w4.

## snips-adapted

| Arm | Strict correct | Correct with gold slots | Intent | Valid JSON schema | Weight GB | Peak GB | P50 ms | P95 ms | Output tokens per request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adapted-bf16 | 22/48 | 22/48 | 47/48 | 48/48 | 3.441 | 3.641 | 1775 | 2417 | 36.7 |
| adapted-w8 | 23/48 | 23/48 | 47/48 | 48/48 | 2.076 | 2.485 | 1284 | 1596 | 36.9 |
| adapted-w4 | 10/48 | 10/48 | 47/48 | 48/48 | 1.371 | 1.794 | 994 | 1271 | 35.6 |
| adapted-w4-emb4 | 11/48 | 11/48 | 47/48 | 48/48 | 0.914 | 1.337 | 796 | 962 | 34.6 |

| Reference → candidate | Paired N | Accuracy change, pp [95%] | Gained / lost | P95 speedup [95%] | Weights saved |
|---|---:|---:|---:|---:|---:|
| adapted-bf16 → adapted-w8 | 48 | +2.08 [+0.00, +6.25] | 1 / 0 | 1.51× [1.24, 1.56] | 39.7% |
| adapted-bf16 → adapted-w4 | 48 | -25.00 [-39.58, -10.42] | 2 / 14 | 1.90× [1.49, 2.16] | 60.2% |
| adapted-bf16 → adapted-w4-emb4 | 48 | -22.92 [-37.50, -8.33] | 2 / 13 | 2.51× [2.10, 2.67] | 73.4% |
| snips/original-bf16 → snips-adapted/adapted-bf16 | 48 | +45.83 [+33.33, +58.33] | 22 / 0 | 1.06× [0.86, 1.45] | 0.0% |
| snips/original-bf16 → snips-adapted/adapted-w4 | 48 | +20.83 [+10.42, +31.25] | 10 / 0 | 2.01× [1.63, 2.44] | 60.2% |

On the observed frontier over 48 paired requests: adapted-w8, adapted-w4-emb4.

Decoder-only frontier: adapted-w8, adapted-w4.
