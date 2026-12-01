# CUDA Graph Optimization

## Capture sizes

The historical R6/R7 configurations used:

- default Graph: decode capture sizes `[1, 2, 4]`;
- G16: `[1, 2, 4, 8, 16]`;
- G32: `[1, 2, 4, 8, 16, 32]`;
- no `torch.compile`; this is not a full compile result.

The clean comparison is **within R6 at the same G16 capture range**: TP2 BF16 G16 versus
TP2 W8 G16. C=8 is **230.1965 → 302.6170 tok/s** and C=16 is
**322.9091 → 393.5454 tok/s**; 18 of 20 workload/concurrency combinations pass the
two-wave gate. The exceptions are image C=16 and text C=2.

Do not use the old `104.89 → 302.62` / `181.28 → 393.55` framing as a pure-W8 result:
it compared an R5 BF16 baseline with an R6 W8+G16 run and mixed quantization with
Graph-range expansion. The under-captured W8 row remains only as a diagnostic.

R6 server logs show `Graph capturing finished` for both TP2 workers (5/5 capture, about
0.12 GiB), but that is an initialization fact, not proof that every request replayed the
intended graph.

## Why Graph matters at higher concurrency

The DP replicas receive a smaller per-replica batch than the global client concurrency. A
larger capture range covers more per-replica shapes and reduces launch/submission gaps. A
Graph capture is not proof that every request replayed the intended graph; R7 records
runtime identity and release logs but still treats Graph replay attribution as an
operational check, not a substitute for an Nsight per-request timeline.

## Negative evidence

- The R7 TP2 W8 G32 saturation task was skipped because GPU telemetry became stale; it is
  not a successful G32 result.
- PP2 G16 did not pass a positive throughput gate relative to the baseline.
- The historical R7 NCCL four-round ablation had 0/20 gate passes; Graph/SHM changes were
  not promoted.

## Reading rule

Do not call the whole PP Nsight capture window's GPU idle ratio a “steady-state pipeline
bubble.” The summary includes initialization, warmup, quality evaluation and multiple
phases; request-level stage boundaries were not isolated.
