# CUDA Graph Optimization

## Capture sizes

The historical R6/R7 configurations used:

- default Graph: decode capture sizes `[1, 2, 4]`;
- G16: `[1, 2, 4, 8, 16]`;
- G32: `[1, 2, 4, 8, 16, 32]`;
- no `torch.compile`; this is not a full compile result.

TP2 W8 at G16 combines two changes relative to the TP2 BF16 baseline: rank-local W8 and a
larger capture range. The reported **104.89 → 302.62 tok/s at C=8** and **181.28 → 393.55
tok/s at C=16** must not be attributed to the quantization kernel alone. The R6 record
explicitly contains the under-captured baseline.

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
