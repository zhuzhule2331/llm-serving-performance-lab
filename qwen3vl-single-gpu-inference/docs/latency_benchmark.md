# Single-GPU serving latency / 单卡推理延迟

RTX 3090, WSL2, vLLM V1. Historical aggregates, not a new GPU benchmark.

## 09C2: B1 BF16 vs B2 Dynamic Triton W8

Both use Compile + CUDA Graph, max model length 4096, token budget 2048, max seqs 8, memory budget 0.85, prefix caching off. TEXT: 33–34 input / 48 output tokens; IMAGE: 95 input / 32 output tokens. Two reversed service rounds; 490 formal requests across five arms. C1 TEXT has 6 requests per arm, C1 IMAGE 4; P95 is descriptive.

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEXT C1 | 68.51 → 60.00 | 73.10 → 60.87 | 26.06 → 16.13 | 27.37 → 16.25 | 1293.94 → 815.77 | 1356.92 → 824.21 | 37.074 → 58.682 |
| TEXT C4 | 95.39 → 75.94 | 106.78 → 84.24 | 25.77 → 16.92 | 27.91 → 17.15 | 1304.71 → 871.18 | 1418.35 → 883.16 | 144.832 → 218.998 |
| TEXT C8 | 145.87 → 98.22 | 163.71 → 100.64 | 26.69 → 17.75 | 27.54 → 17.85 | 1401.86 → 932.71 | 1411.00 → 938.68 | 273.533 → 411.075 |
| IMAGE C1 | 88.13 → 61.48 | 88.36 → 62.20 | 24.88 → 15.97 | 24.93 → 16.01 | 859.12 → 556.79 | 861.18 → 558.37 | 37.273 → 57.469 |
| IMAGE C4 | 215.21 → 119.44 | 225.03 → 128.65 | 25.81 → 16.73 | 29.40 → 17.28 | 1012.22 → 636.68 | 1079.89 → 647.85 | 124.396 → 199.622 |

Source: [closed CSV](../results/serving/closed_loop.csv) · [protocol](benchmark_protocol.md).

## 09C2 and 09C3: all arms, aggregate metrics

B0 BF16 Eager; B1 BF16 Graph; B2 Dynamic Triton W8 Graph; B3 Hybrid Eager; B4 Hybrid Graph; B5 hybrid ablation (09C3 only). Do not pool experiments. B4 improves C1 TPOT but has higher TTFT and weaker high-concurrency throughput than B2.

### 09C2

| arm | workload | concurrency | requests | prompt_tokens_total | output_tokens_total | avg_in_len | avg_out_len | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 110.29 | 142.32 | 50.15 | 58.81 | 1665.59 | 1964.76 | 19.21 |
| B0 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 261.78 | 317.97 | 51.93 | 63.91 | 1877.16 | 2261.22 | 67.60 |
| B0 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 96.97 | 104.18 | 42.13 | 46.80 | 2074.58 | 2298.22 | 22.68 |
| B0 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 152.22 | 163.33 | 43.38 | 47.06 | 2173.21 | 2375.28 | 86.45 |
| B0 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 202.37 | 231.32 | 46.51 | 53.92 | 2381.03 | 2754.90 | 158.58 |
| B1 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 88.13 | 88.36 | 24.88 | 24.93 | 859.12 | 861.18 | 37.27 |
| B1 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 215.21 | 225.03 | 25.81 | 29.40 | 1012.22 | 1079.89 | 124.40 |
| B1 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 68.51 | 73.10 | 26.06 | 27.37 | 1293.94 | 1356.92 | 37.07 |
| B1 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 95.39 | 106.78 | 25.77 | 27.91 | 1304.71 | 1418.35 | 144.83 |
| B1 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 145.87 | 163.71 | 26.69 | 27.54 | 1401.86 | 1411.00 | 273.53 |
| B2 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 61.48 | 62.20 | 15.97 | 16.01 | 556.79 | 558.37 | 57.47 |
| B2 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 119.44 | 128.65 | 16.73 | 17.28 | 636.68 | 647.85 | 199.62 |
| B2 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 60.00 | 60.87 | 16.13 | 16.25 | 815.77 | 824.21 | 58.68 |
| B2 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 75.94 | 84.24 | 16.92 | 17.15 | 871.18 | 883.16 | 219.00 |
| B2 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 98.22 | 100.64 | 17.75 | 17.85 | 932.71 | 938.68 | 411.07 |
| B3 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 126.10 | 133.75 | 51.77 | 52.04 | 1733.83 | 1740.75 | 18.46 |
| B3 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 223.29 | 235.49 | 71.46 | 74.68 | 2405.97 | 2531.55 | 52.80 |
| B3 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 118.85 | 121.25 | 51.72 | 52.84 | 2549.00 | 2603.12 | 18.78 |
| B3 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 195.35 | 232.86 | 71.72 | 80.51 | 3532.56 | 4016.94 | 53.34 |
| B3 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 202.82 | 211.86 | 71.18 | 75.92 | 3547.89 | 3768.69 | 107.04 |
| B4 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 75.16 | 76.12 | 15.20 | 15.22 | 546.45 | 547.50 | 58.55 |
| B4 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 136.58 | 149.81 | 18.01 | 18.80 | 689.81 | 730.99 | 182.95 |
| B4 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 73.22 | 76.35 | 15.26 | 15.61 | 789.00 | 810.17 | 60.69 |
| B4 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 113.02 | 114.42 | 17.49 | 18.15 | 935.71 | 965.41 | 203.06 |
| B4 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 116.88 | 119.45 | 18.52 | 19.22 | 987.35 | 1020.70 | 386.83 |

### 09C3

| arm | workload | concurrency | requests | prompt_tokens_total | output_tokens_total | avg_in_len | avg_out_len | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 61.85 | 62.96 | 16.02 | 16.04 | 558.69 | 559.32 | 57.28 |
| B2 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 117.95 | 124.24 | 16.80 | 17.34 | 639.46 | 644.62 | 199.43 |
| B2 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 57.35 | 59.08 | 16.17 | 16.34 | 817.32 | 825.10 | 58.64 |
| B2 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 76.29 | 80.58 | 16.96 | 17.13 | 876.41 | 882.07 | 218.52 |
| B2 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 100.76 | 115.27 | 17.69 | 17.89 | 936.42 | 944.33 | 409.80 |
| B4 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 77.53 | 83.38 | 15.50 | 15.87 | 559.56 | 568.23 | 57.25 |
| B4 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 137.50 | 143.87 | 17.76 | 18.88 | 676.76 | 728.07 | 184.79 |
| B4 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 70.11 | 71.31 | 15.15 | 15.34 | 781.56 | 791.26 | 61.34 |
| B4 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 120.46 | 126.73 | 17.63 | 19.14 | 947.87 | 1022.80 | 199.93 |
| B4 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 118.43 | 142.29 | 18.43 | 18.62 | 990.57 | 1003.28 | 386.04 |
| B5 | IMAGE | 1 | 4 | 380 | 128 | 95.00 | 32.00 | 75.17 | 77.01 | 15.19 | 15.22 | 546.96 | 547.69 | 58.59 |
| B5 | IMAGE | 4 | 16 | 1520 | 512 | 95.00 | 32.00 | 138.26 | 141.90 | 17.12 | 17.20 | 668.90 | 672.82 | 190.78 |
| B5 | TEXT | 1 | 6 | 204 | 288 | 34.00 | 48.00 | 72.56 | 73.97 | 15.10 | 15.25 | 783.04 | 789.09 | 61.31 |
| B5 | TEXT | 4 | 24 | 810 | 1152 | 33.75 | 48.00 | 113.21 | 118.17 | 17.16 | 17.24 | 920.01 | 924.56 | 208.19 |
| B5 | TEXT | 8 | 48 | 1608 | 2304 | 33.50 | 48.00 | 116.86 | 118.44 | 17.79 | 18.04 | 954.42 | 964.30 | 400.53 |

## Workload characterization

Derived from `closed_loop.csv` only. Execution totals sum every formal request in the aggregate table; the per-round (`closed_loop_phases.csv`) and Final Auto tables are separate job plans and are not added to these totals. 09C2 and 09C3 share the same TEXT/IMAGE input plan but run different arm sets; their throughputs must not be pooled.

| Experiment | Workload | Arms | Formal requests | Prompt tokens | Completion tokens | Avg input (tok/req) | Avg output (tok/req) | Prompt min–max (tok) | Completion min–max (tok) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 09C2 | TEXT | 5 | 390 | 13110 | 18720 | 33.62 | 48.00 | 33–34 | 48–48 |
| 09C2 | IMAGE | 5 | 100 | 9500 | 3200 | 95.00 | 32.00 | 95–95 | 32–32 |
| 09C3 | TEXT | 3 | 234 | 7866 | 11232 | 33.62 | 48.00 | 33–34 | 48–48 |
| 09C3 | IMAGE | 3 | 60 | 5700 | 1920 | 95.00 | 32.00 | 95–95 | 32–32 |

Experiment totals: 09C2 490 requests / 22610 prompt / 21920 completion tokens; 09C3 294 / 13566 / 13152; combined 784 requests / 36176 prompt / 35072 completion tokens.

09C2 uses five arms × 98 formal requests (49 per reversed block) = 490; 09C3 uses three arms × 98 = 294. TEXT carries 48 completion tokens per request, IMAGE 32. The aggregate CSV preserves request counts and length ranges but not distinct sample IDs, so a frozen-workload-pool entry count for 09C2/09C3 cannot be reconstructed from it; only the per-block plan (49 requests) and the per-request ranges above are asserted.

## Further evidence

- [All individual rounds and Final Auto fixed-concurrency jobs](latency_rounds.md)
- [Open-loop SLO and goodput](latency_open_loop.md)

TTFT: first SSE content minus request start. TPOT: first-to-last SSE content duration / max(output tokens − 1, 1). E2E: request start to completion. Percentiles use pooled request samples with linear interpolation. TPOT is a client approximation, not a percentile of individual inter-token gaps. Throughput sums completed output tokens over summed wave duration. Never derive TPOT from inverse aggregate throughput.
