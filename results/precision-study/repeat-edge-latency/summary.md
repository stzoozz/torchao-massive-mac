# Repeat latency on the Apple M4

Each mode processes the same 24 fresh MASSIVE Work-dev requests in three rounds. Each run reloads the fitted MLX model and warms up on three other utterances. P95 is the second-slowest observed raw-text-to-decoded-output request in each block. The main statistic is the median of the three block P95s.

| Mode | P95 round 1 (s) | Round 2 | Round 3 | Median P95 (s) | Speedup vs BF16 | Identical outputs | Correct per round |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1.930 | 1.776 | 1.779 | 1.779 | 1.00× | 24/24 | 11, 11, 11 |
| W8 | 1.461 | 1.456 | 1.431 | 1.456 | 1.22× | 24/24 | 11, 11, 11 |
| W6 | 1.349 | 1.381 | 1.436 | 1.381 | 1.29× | 24/24 | 11, 11, 11 |

Early, middle and late positions rotate across modes. These repeats assess within-device variability on 24 unique requests. Some thermal or background drift may remain.

Run order was BF16 → W8 → W6 / W8 → W6 → BF16 / W6 → BF16 → W8.
