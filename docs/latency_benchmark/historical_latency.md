# Independent historical serving experiments / 早期独立实验

Do not combine these with 09C2 MLP or R6/R7 results.

## Exp08 scheduler token-budget sweep

Reported means of measured runs; not request P50/P95.

| mbt | workload | target_concurrency | prompt_tokens | completion_tokens | n_measured | TTFT mean (ms) | TTFT SD | TPOT mean (ms/tok) | TPOT SD | Output tok/s mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | C1 | 1 | 2048 | 128 | 6 | 600.66 | 6.39 | 28.05 | 0.74 | 30.75 |
| 512 | C2 | 2 | 2048 | 128 | 6 | 956.46 | 38.50 | 32.36 | 1.14 | 49.83 |
| 512 | C4 | 4 | 2048 | 128 | 6 | 1650.93 | 53.42 | 35.87 | 1.25 | 80.17 |
| 512 | C8 | 8 | 2048 | 128 | 6 | 2955.19 | 165.65 | 48.03 | 2.74 | 108.16 |
| 2048 | C1 | 1 | 2048 | 128 | 6 | 578.67 | 27.57 | 28.39 | 1.61 | 30.65 |
| 2048 | C2 | 2 | 2048 | 128 | 6 | 850.89 | 24.89 | 30.77 | 0.67 | 53.47 |
| 2048 | C4 | 4 | 2048 | 128 | 6 | 1670.34 | 68.10 | 34.94 | 1.11 | 83.15 |
| 2048 | C8 | 8 | 2048 | 128 | 6 | 2963.76 | 96.83 | 46.40 | 1.71 | 114.24 |
| 4096 | C1 | 1 | 2048 | 128 | 6 | 568.49 | 8.56 | 27.90 | 0.39 | 31.12 |
| 4096 | C2 | 2 | 2048 | 128 | 6 | 850.41 | 28.95 | 31.33 | 0.92 | 52.85 |
| 4096 | C4 | 4 | 2048 | 128 | 6 | 1665.06 | 51.46 | 34.70 | 0.77 | 84.01 |
| 4096 | C8 | 8 | 2048 | 128 | 6 | 2960.61 | 85.97 | 44.41 | 1.13 | 118.35 |

Source: [exp08 CSV](../../results/exp08_condition_summary.csv).

## Exp11 prefix-reuse interaction

Original aggregate values and block minima/maxima, not request percentiles.

| reuse | mbt | n_bursts | n_blocks | compute_per_request | ttft_ms | ttft_ms_block_min | ttft_ms_block_max | tpot_ms | tpot_ms_block_min | tpot_ms_block_max | out_tok_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | 512 | 6 | 3 | 2024.00 | 2846.18 | 2838.98 | 2850.37 | 47.89 | 47.71 | 48.10 | 109.45 |
| P0 | 2048 | 6 | 3 | 2020.33 | 2517.06 | 2509.73 | 2522.47 | 48.47 | 47.89 | 48.91 | 116.57 |
| P0 | 4096 | 6 | 3 | 2020.33 | 2684.63 | 2663.20 | 2699.85 | 47.29 | 46.92 | 47.78 | 116.98 |
| P50 | 512 | 6 | 3 | 1072.00 | 1616.97 | 1614.50 | 1619.42 | 40.88 | 40.75 | 41.05 | 145.75 |
| P50 | 2048 | 6 | 3 | 1072.00 | 1650.75 | 1641.84 | 1657.77 | 39.20 | 38.94 | 39.61 | 153.23 |
| P50 | 4096 | 6 | 3 | 1072.00 | 1796.67 | 1785.62 | 1802.76 | 38.28 | 38.09 | 38.42 | 153.21 |
| PHIGH | 512 | 6 | 3 | 112.00 | 274.63 | 274.23 | 274.97 | 33.71 | 33.52 | 34.03 | 223.37 |
| PHIGH | 2048 | 6 | 3 | 112.00 | 338.62 | 335.56 | 341.70 | 33.64 | 33.27 | 34.20 | 221.47 |
| PHIGH | 4096 | 6 | 3 | 112.00 | 334.01 | 331.20 | 336.52 | 33.29 | 32.97 | 33.79 | 223.94 |

Source: [exp11 CSV](../../results/exp11_cell_summary.csv).

## LM Head independent ABBA/BAAB

Derived request-level descriptive P50/P95 using linear interpolation within each original stage, plus pooled mode. BF16 weights remained resident; not a memory-saving claim. No significance or full-model MLP attribution. E2E only where source contains it. No throughput inferred from reciprocal TPOT.

### vec4

| Group | Value | n | TTFT mean | TTFT P50 | TTFT P95 | TPOT mean | TPOT P50 | TPOT P95 | E2E mean | E2E P50 | E2E P95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stage | A1_BF16 | 8 | 60.46 | 60.09 | 67.11 | 25.14 | 24.86 | 26.25 | 3253.01 | 3216.53 | 3392.22 |
| stage | B1_VEC4 | 8 | 57.57 | 58.89 | 64.88 | 24.69 | 24.57 | 26.04 | 3193.54 | 3171.08 | 3370.73 |
| stage | B2_VEC4 | 8 | 56.99 | 55.69 | 63.44 | 24.73 | 24.75 | 25.37 | 3198.17 | 3198.97 | 3275.98 |
| stage | A2_BF16 | 8 | 58.70 | 57.16 | 66.75 | 26.05 | 26.08 | 26.75 | 3366.63 | 3372.45 | 3462.27 |
| mode | BF16 | 16 | 59.58 | 59.55 | 68.12 | 25.59 | 25.58 | 26.66 | 3309.82 | 3307.17 | 3446.98 |
| mode | VEC4 | 16 | 57.28 | 57.54 | 64.27 | 24.71 | 24.64 | 25.73 | 3195.86 | 3180.22 | 3332.75 |

Source: [vec4 CSV](../../int8-lm-head/vec4/serving/results.csv).

### abba

| Group | Value | n | TTFT mean | TTFT P50 | TTFT P95 | TPOT mean | TPOT P50 | TPOT P95 | E2E mean | E2E P50 | E2E P95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stage | A1_BF16 | 12 | 56.79 | 56.55 | 62.62 | 24.48 | 24.39 | 25.10 | — | — | — |
| stage | B1_INT8 | 12 | 55.20 | 54.89 | 60.91 | 24.10 | 24.08 | 24.87 | — | — | — |
| stage | B2_INT8 | 12 | 55.71 | 56.22 | 63.68 | 24.38 | 24.38 | 25.20 | — | — | — |
| stage | A2_BF16 | 12 | 54.67 | 52.39 | 63.93 | 25.76 | 25.77 | 26.72 | — | — | — |
| mode | BF16 | 24 | 55.73 | 53.23 | 63.30 | 25.12 | 24.99 | 26.58 | — | — | — |
| mode | INT8 | 24 | 55.45 | 55.04 | 63.10 | 24.24 | 24.14 | 25.08 | — | — | — |

Source: [abba CSV](../../int8-lm-head/artifacts/profiling/graph_abba_20261018_180248/results.csv).

### baab

| Group | Value | n | TTFT mean | TTFT P50 | TTFT P95 | TPOT mean | TPOT P50 | TPOT P95 | E2E mean | E2E P50 | E2E P95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stage | B1_INT8 | 12 | 52.21 | 52.05 | 57.98 | 23.91 | 23.75 | 24.92 | — | — | — |
| stage | A1_BF16 | 12 | 57.94 | 58.73 | 65.06 | 25.52 | 25.58 | 26.15 | — | — | — |
| stage | A2_BF16 | 12 | 59.83 | 58.87 | 71.54 | 25.72 | 25.82 | 26.52 | — | — | — |
| stage | B2_INT8 | 12 | 56.86 | 58.09 | 66.43 | 24.88 | 24.86 | 25.80 | — | — | — |
| mode | INT8 | 24 | 54.53 | 52.49 | 63.31 | 24.39 | 24.12 | 25.67 | — | — | — |
| mode | BF16 | 24 | 58.88 | 58.87 | 67.32 | 25.62 | 25.70 | 26.40 | — | — | — |

Source: [baab CSV](../../int8-lm-head/artifacts/profiling/graph_baab_20261018_184013/results.csv).
