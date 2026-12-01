# Performance Analysis

## TP2 pure W8 at the same G16 range

The R6 raw archive contains both arms of a clean same-G16 comparison: TP2 BF16 G16 and
TP2 W8 G16 share model, corpus, batch size, concurrency and capture range. The exact
short-text values in `data/r6_tp2_text.csv` are:

| Config | C=8 | C=16 |
|---|---:|---:|
| TP2 BF16 G16 | 230.1965 tok/s | 322.9091 tok/s |
| TP2 W8 G16 | 302.6170 tok/s | 393.5454 tok/s |
| Ratio | 1.3146× | 1.2187× |

Across all 20 workload/concurrency combinations, **18 pass** the two-wave performance
gate. The exceptions are image C=16 (0.9618×) and text C=2 (1.2941× throughput but
max-wave TTFT ratio 1.1269, above the 1.10 limit). This is the pure-W8 result.

The earlier `104.89 → 302.62` / `181.28 → 393.55` framing compared an R5 BF16 baseline
with an R6 W8+G16 run, so it mixed quantization with Graph-range expansion. It is not
the primary claim. The under-captured `TP2 W8` (no G16) row remains in the table only as
a diagnostic; it is not a fair kernel-only baseline.

## Memory and KV

R6 server logs (A-grade) record:

- model loading per rank: **8.49 → 5.96 GiB**;
- logical KV token capacity: **142,384 → 179,232**.

The W8 load took about 47 s versus about 8 s for BF16 because the overlay quantizes during
loading. These are model-loading/accounting values, not total process memory and not
request concurrency. The TP2 W8 sampled peak was near 24 GiB, and final physical residency
was not independently proven. See `docs/evidence/r6_runtime_evidence.md`.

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

The MG02 generator and MG03 workers are now recovered under
`communication/source/`. Their runtime identity is **not** verified: no original
`source_sha256.txt` or run log was found, so the recovered source does not convert the
communication table from H to A. See `communication/source/README.md`.

## Negative results that stay negative

- PP2 stage partitions did not pass the throughput gate (0/20 for both 16/20 and 20/16).
- R7 TP2 W8 G32 saturation was skipped after telemetry became stale.
- Three context tasks lacked enough admitted real cases.
- Long-context real training was not completed.
- PP microbatch scheduling was not implemented.
