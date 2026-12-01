# Recovered Communication Source

This directory contains source copies recovered from the private release supplement
`MG04_R7_release_private_evidence_supplement.zip` (SHA256
`799e83a35435e4ad6bed3f618b0d90f1667dc934beb54fc38278efe3ee04753d`). The supplement
has 20 files; its `SHA256SUMS.txt` covers the 18 payload files and all 18 hashes pass.

The recovered R6 archive `mg04_real_r6_20261201_133958_MuD9Fd.tar.gz` (SHA256
`b84dc5e41ffa022a19e13f2410340a4855b2a0d5dad7b0e27e755bb23cae6fef`) was independently
checked against its internal `artifact_sha256.txt`: **236 / 236** artifacts passed. That
archive contains R6 results and overlays, not the MG02/MG03 runtime source tree.

## MG02: host-mapped AllReduce

`mg02_project_queue_r2_resume.py` is the recovered experiment generator. It is **not**
a complete final kernel: it patches private `custom.cu` and `watch.py` files that are
not present in the supplement. The generator contains the actual candidate code paths:

- `add_pair` and `reduce_vec<2>/reduce_vec<8>` for packed BF16 addition;
- `fused_reduce_publish` for writing the reduced value into the next bank while
  publishing it to the peer;
- a double-bank layout with a copy-engine publish option;
- a controlled NCCL pair branch with `NCCL_ALGO=Ring`, `NCCL_PROTO=Simple`,
  four channels, 8 MiB buffer, P2P/IB/cuMem disabled;
- correctness checks, input and reduce mismatch checks, guard-byte checks, and
  paired scalar/vector timing;
- barrier accounting for the V1/V2/V3 layouts.

`mg02_recovered_kernel_fragments.cu.fragment` extracts those fragments verbatim from
the generator. It is deliberately not presented as a compilable kernel.

`mg02_nccl_pair_driver.py` is the recovered driver for the same-program custom/NCCL
pair, and `mg02a_nccl_microbenchmark.py` is the standalone NCCL single/batched
microbenchmark. Both depend on a generated `custom` binary or on runtime paths that
are not in this repository.

**Status:** `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED`. No local `source_sha256.txt`
for the original MG02 run was found, and no original GPU/controller log is included.
The recovered files therefore prove implementation content, not that a particular
historical binary was the one that produced `data/communication_mg02.csv`.

## MG03: native and PyTorch overlap experiments

`mg03_pipeline_worker.cu` is the native host-mapped worker:

- two non-blocking CUDA streams, `pub` and `red`;
- a rank-symmetric host-mapped buffer with one region per rank, guarded by `0xa5`
  bytes before and after each payload;
- host registration and device-pointer mapping; no P2P and no GPUDirect;
- chunk modes: whole transfer, serial chunks, and overlap chunks;
- a socket sequence barrier between publish and reduce;
- seeded BF16 inputs, a reference sum check, sentinel checks, and stress runs.

The layout is a **two-bank, rank-symmetric host-mapped layout**: one bank for each
rank's published data. It is not a temporal ping-pong of a next data bank; do not call
it a full double-buffered pipeline.

`mg03_pipeline_torch.py` is the PyTorch/NCCL reference:

- separate `comp` and `comm` streams;
- per-chunk `ready`/`done` CUDA events;
- serial-chunk mode waits for the previous chunk's `done` event;
- overlap-chunk mode lets host scheduling enqueue the next compute chunk without
  that previous-chunk wait, while each all-reduce is still an async NCCL operation
  joined at the end;
- correctness checks against an FP32 reference, with `torch.equal` for linear and
  `assert_close` for the MLP path.

`mg03_pipeline_queue.py` is the recovered driver, with the prior-run directory
retained as a relative run name (no absolute path). It builds `native_worker` with
`nvcc`, runs native and torch cases, validates worker/exit counts, and computes
serial/overlap comparisons only if the actual workloads complete.

The launcher embeds gzip/base64 copies. `mg03_launcher_manifest.json` records the
three source/payload SHA256 pairs; all three are byte-equal. The launcher itself is
not copied because it duplicates the payload and contains server-specific paths.

**Status:** `SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED`. The source/payload identity
is proven, but no GPU log or result archive for MG03 is present. No overlap speedup,
latency reduction, or correctness-under-load claim is made.

## Public rule

These files are historical references, not a portable build. Do not compile and run
them as a production kernel, and do not add them to a global `PYTHONPATH`. The
recovered source cannot be tied to a run identity without an original
`source_sha256.txt` or a matching archived controller log.
