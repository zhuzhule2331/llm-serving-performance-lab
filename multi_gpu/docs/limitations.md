# Limitations and Claim Boundaries

## Do not claim

- a full Qwen3-VL multimodal training run;
- real 4K/8K/16K/32K long-context completion;
- TP2 W8 is lossless;
- TP2 W8 G32 saturated successfully;
- PP microbatch scheduling is implemented;
- PP2 stage balance is optimized;
- DP COST routing is universally better than RR;
- custom AllReduce beats NCCL;
- communication microbenchmark gains are end-to-end model gains;
- 509.06 tok/s divided by a different-protocol single-card number is a valid speedup;
- physical GPU residency is proven by allocated/reserved memory;
- the final archive contains all original source or a reproducible 223 GB dataset.

## Required qualifiers

| Value | Qualifier |
|---|---|
| 104.89→302.62 tok/s | R6, text, C=8, TP2 BF16 G16 → TP2 W8 G16; includes Graph capture-range expansion |
| 181.28→393.55 tok/s | R6, text, C=16, same boundary |
| 8.49→5.96 GiB | R6 per-rank model loading; not total process memory |
| 142,384→179,232 KV | logical capacity; not concurrency |
| 509.06 tok/s | R7 DP2 W8 RR G32 text C=64; same R7 protocol only |
| 266.25 vs 239.45 tok/s | R7 mixed C=32 COST vs RR; gate 5/16 |
| 38.35%–46.42% | MG02 custom V1→V3 communication microbenchmark; H grade |
| 57/64 | R7 TP2 W8 quality on a frozen 64-case cohort; not general quality |
| 11 PASS / 4 SKIPPED | R7 task execution; skipped is not success |

## Source gaps

- Original MG02/MG03 communication source is missing.
- Native CUDA/C++/AVX source is missing.
- Full R5/R6 raw archives are not present; R6 values are H-grade record values.
- Raw Nsight SQLite/reports and model weights are not distributed.
- The 245 MB local R7 full archive is not the 223 GB local research asset and was not fully
  extracted; only selected source and small summaries were read.
