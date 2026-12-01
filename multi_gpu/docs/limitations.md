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
- the recovered MG02/MG03 source proves the original run identity;
- MG03 produced an overlap speedup without a recovered GPU log;
- there is a second 223 GB local archive.

## Required qualifiers

| Value | Qualifier |
|---|---|
| 230.1965→302.6170 tok/s | R6, text, C=8, TP2 BF16 G16 → TP2 W8 G16, same capture range; 18/20 gate |
| 322.9091→393.5454 tok/s | R6, text, C=16, same boundary |
| 8.49→5.96 GiB | R6 per-rank model loading; not total process memory; W8 load time ~47 s vs ~8 s |
| 142,384→179,232 KV | logical capacity; not concurrency |
| 59/64 vs 57/64 | R6 TP2 BF16 vs W8 on a frozen 64-case cohort; three lost, one gained |
| 509.06 tok/s | R7 DP2 W8 RR G32 text C=64; same R7 protocol only |
| 266.25 vs 239.45 tok/s | R7 mixed C=32 COST vs RR; gate 5/16 |
| 38.35%–46.42% | MG02 custom V1→V3 communication microbenchmark; H grade |
| 57/64 | R7 TP2 W8 quality on a frozen 64-case cohort; not general quality |
| 11 PASS / 4 SKIPPED | R7 task execution; skipped is not success |

## Source status

- MG02 generator/drivers and MG03 native/PyTorch workers are recovered and public under
  `communication/source/`.
- MG02 status: `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED`. The private
  `custom.cu`/`watch.py`, generated binary and original `source_sha256.txt` are absent.
- MG03 status: `SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED`. The launcher payloads match
  the source, but no GPU log/result archive was recovered.
- The communication table remains H-grade; recovered source does not upgrade its run
  identity.
- Full R5 raw archive is absent; R6 comparisons using an R5 baseline remain inherited.
- Raw Nsight SQLite/reports, model weights and raw corpus are not distributed.

## Archive-size correction

The local R7 full container is **245,004,235 bytes** (about 234 MiB / 245 MB), with SHA256
`2606ced120774eadd7500ec993d59ff920efbf8c7f07c5cb2a454e6090913f11`. It is not a 223 GB
archive. No other 223 GB research archive is known in this workspace. The container was
not unpacked wholesale or committed; only selected source and small summaries were read.
