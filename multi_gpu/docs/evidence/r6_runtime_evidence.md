# R6 Runtime Evidence

This note upgrades the R6 performance, memory/KV and quality values from a transcribed
record to archive-backed evidence. It does not upgrade any R5 value: the R5 raw archive
is still missing, and R6 comparison rows that use an R5 baseline remain inherited
comparisons.

## Archive validation

| Artifact | SHA256 | Check |
|---|---|---|
| `MG04_R7_release_private_evidence_supplement.zip` | `799e83a35435e4ad6bed3f618b0d90f1667dc934beb54fc38278efe3ee04753d` | 20 files; 18 `SHA256SUMS.txt` payloads verified |
| `mg04_real_r6_20261201_133958_MuD9Fd.tar.gz` | `b84dc5e41ffa022a19e13f2410340a4855b2a0d5dad7b0e27e755bb23cae6fef` | 236 / 236 `artifact_sha256.txt` entries pass; 238 tar members; no unsafe path |
| R7 full archive | `2606ced120774eadd7500ec993d59ff920efbf8c7f07c5cb2a454e6090913f11` | 245,004,235 bytes; not the erroneous 223 GB value |

The R6 archive contains 12 tasks: **11 PASS, 1 SKIPPED**. The skipped task is
`PP2_EAGER` (`PP_BASE_ALREADY_WORKS`); a skip is not a success.

## Pure W8 ablation at the same G16 capture range

The important comparison is **within R6**: both arms use G16
(`cudagraph_capture_sizes=[1,2,4,8,16]`), the same model, corpus, batch size and
concurrency. Only the MLP weight mode changes.

| Workload | C | TP2 BF16 G16 | TP2 W8 G16 | Ratio |
|---|---:|---:|---:|---:|
| text | 8 | **230.1965** | **302.6170** | 1.3146× |
| text | 16 | **322.9091** | **393.5454** | 1.2187× |

Across the 20 workload/concurrency combinations, **18 pass** the two-wave performance
gate. The two failures are:

- image, C=16: 0.9618× throughput; max-wave TTFT ratio 1.2907; TPOT ratio 1.1157;
- text, C=2: 1.2941× throughput but max-wave TTFT ratio 1.1269, above 1.10.

This is the correct pure-W8 headline. It removes the earlier confound in the old
`104.89 → 302.62` / `181.28 → 393.55` framing, which compared an R5 BF16 baseline with
an R6 W8+G16 run and therefore mixed quantization with Graph-range expansion. The old
joint number is not the primary claim and is not used in the README table.

The exact per-combination table is `data/r6_pure_w8_gate.csv`. The full 600-row
comparison table (including R5→R6 inherited rows) is `data/r6_comparison.csv`.

## Model loading and KV capacity

| Task | Model loading GiB/rank | Logical KV tokens | Scope | Source line |
|---|---:|---:|---|---|
| TP2 BF16 G16 | 8.49 | 142,384 | per rank, 2 workers | `TP2_G16/server0.log:210`, `:217` |
| TP2 W8 G16 | 5.96 | 179,232 | per rank, 2 workers | `TP2_W8_LOCAL_G16/server0.log:1565`, `:1716` |
| TP2 W8 (under-captured) | 5.96 | 179,232 | per rank, 2 workers | `TP2_W8_LOCAL/server0.log:1565`, `:1716` |
| TP1 W8 G16 | 11.59 | 45,072 | single replica | `TP1_W8_G16/server0.log:197`, `:274` |
| DP2 W8 RR G16 | 11.59 | 45,072 per replica | two independent replicas | `DP2_W8_RR_G16/server0.log:197`, `:274` (server1 agrees) |
| PP2 G16 | 9.02 | 128,432 | per PP worker | `PP2_G16/server0.log:209`, `:214` |

The values are model-loading/accounting and logical capacity, not total process memory
or request concurrency. Physical residency is not proven. The W8 load took about 47 s
versus about 8 s for BF16 in the same R6 runs because the overlay performs quantization
work during loading. The memory reduction is not a latency win.

The complete structured facts, including source-log SHA256 values, are in
`data/r6_runtime_facts.json`; the compact table is `data/r6_memory_kv.csv`.

## Graph and worker attestation

Sanitized excerpts from the original logs (private model/server paths redacted):

```text
TP2_G16:
  Worker_TP0 / Worker_TP1 present
  Model loading took 8.49 GiB memory
  GPU KV cache size: 142,384 tokens
  Graph capturing finished in 2 secs, took 0.12 GiB (both workers)
  Capturing CUDA graphs (FULL): 100% 5/5

TP2_W8_LOCAL_G16:
  [MG04-TP-W8-BOOT] PID=... SHA256=8efa2e59... (multiple processes)
  Worker_TP0 / Worker_TP1 present
  Model loading took 5.96 GiB memory
  GPU KV cache size: 179,232 tokens
  Graph capturing finished in 2 secs, took 0.11–0.12 GiB
  Worker_TP0: 72 quantized projections; Worker_TP1: 72
  [MLP-W8-SINGLE] RELEASED lines: 144 total (72 per rank)
```

The W8 proof is not inferred from a config label: the server logs contain the boot
marker, the plugin/kernel hash, the per-projection `QUANTIZED` records, and the
`RELEASED` markers. The plugin and kernel hashes match the public overlay files.

## Quality

R6 `quality_matrix.csv` is the source for the R6 rows:

| Task | Correct / 64 |
|---|---:|
| PP2 BASE | 58 |
| TP2 BF16 G16 | 59 |
| TP2 W8 | 57 |
| TP2 W8 G16 | 57 |
| TP1 W8 G16 | 57 |
| DP2 W8 RR G16 | 57 |
| DP2 W8 COST G16 | 57 |
| PP2 B1024 | 58 |
| PP2 B4096 | 58 |
| PP2 G16 | 58 |

The same-G16 pair is TP2 BF16 **59/64** versus TP2 W8 **57/64**, with three lost cases
and one gained case in `quality_delta.csv`. This is a frozen 64-case cohort, not a
general quality claim and not losslessness.

## What is still not verified

- R5 raw archive and R5 independent rerun;
- MG02/MG03 runtime identity (`source_sha256.txt` was not found);
- raw Nsight `.nsys-rep`/SQLite, raw corpus, model weights;
- the 245,004,235-byte R7 container was not unpacked wholesale;
- no new GPU job was started for this audit.
