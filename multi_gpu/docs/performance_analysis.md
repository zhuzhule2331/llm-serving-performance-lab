# Performance Analysis

## TP2 quantization + Graph range

R6 recorded TP2 BF16 G16, TP2 W8 without G16, and TP2 W8 G16. The short-text values in
`data/r6_tp2_text.csv` show:

| Config | C=8 | C=16 |
|---|---:|---:|
| TP2 BF16 G16 | 230.20 tok/s | 322.91 tok/s |
| TP2 W8, under-captured | 96.17 | 184.61 |
| TP2 W8 G16 | 302.62 | 393.55 |

The under-captured W8 path is not a fair kernel-only baseline. The R6 record attributes the
large jump to **both** rank-local W8 and the larger Graph capture range. Do not label the
whole jump as a quantization speedup.

## Memory and KV

R6 record values:

- model loading per rank: **8.49 → 5.96 GiB**;
- logical KV token capacity: **142,384 → 179,232**.

These are model-loading/accounting values, not total process memory and not request
concurrency. The TP2 W8 sampled peak was near 24 GiB, and the final physical residency was
not independently proven.

## R7 saturation

The R7 matrix is the authoritative source for C=16/32/64/128. Key observations:

- DP2 W8 RR G32 text C=64: **509.06 tok/s**;
- DP2 W8 COST G32 mixed C=64: **275.77 tok/s**;
- single-card TP1 W8 G32 text C=64: **347.05 tok/s**;
- DP2 RR vs COST mixed C=32: **239.45 → 266.25 tok/s**;
- DP2 RR vs COST long C=32: **138.79 → 165.10 tok/s**.

The 509.06 vs 347.05 values use the same R7 saturation protocol but different topology and
replica count; they are a descriptive efficiency observation, not a universal scaling
claim. RR beat COST on text at C=64, so routing is workload-dependent.

## NCCL

R7's four-round NCCL ablation reports 20/20 geometric means below 1, median 0.9597, range
0.9121–0.9936. It did **not** improve the model path. Preserve default NCCL.

## Communication microbenchmark

The MG02 custom V3 reduced its V1 P50 by 38.35%–46.42%, but same-program NCCL was faster in
all eight configurations. The 1 MiB × 16 point was custom 251.05 µs vs NCCL 231.03 µs.
This is a communication microbenchmark, not a serving speedup.

## Negative results that stay negative

- PP2 stage partitions did not pass the throughput gate (0/20 for both 16/20 and 20/16).
- R7 TP2 W8 G32 saturation was skipped after telemetry became stale.
- Three context tasks lacked enough admitted real cases.
- Long-context real training was not completed.
- PP microbatch scheduling was not implemented.
