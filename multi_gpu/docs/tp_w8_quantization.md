# TP2 W8 Quantization

## Shapes

| Projection | Full Qwen3-VL text MLP | TP2 local shape | Parallel type |
|---|---:|---:|---|
| Gate-Up fused | `[24576, 4096]` | `[12288, 4096]` | column parallel |
| Down | `[4096, 12288]` | `[4096, 6144]` | row parallel |

The actual R7 contract records exactly these local shapes. Gate and Up remain paired in the
fused local projection. Down writes a local `[M, 4096]` output; the outer row-parallel
AllReduce restores the full activation.

## Quantization loop

For each local weight output row `n`:

```text
s_w[n] = max_k |W[n,k]| / 127
q_w[n,k] = clamp(round(W[n,k] / s_w[n]), -127, 127)
```

The historical overlay performs chunked quantization to avoid a full FP32 copy, registers
the INT8 weight and FP32 row scales as non-persistent buffers, and optionally replaces the
original BF16 parameter with a meta tensor after release. The two ranks each release
**72 MLP projections** (Gate-Up + Down across 36 layers).

For activation quantization at M>1:

```text
s_x[m] = max(max_k |X[m,k]|, 1e-8) / 127
Xq[m,k] = clamp(round(X[m,k] / s_x[m]), -127, 127)
I[m,n] = Σ_k Xq[m,k] q_w[n,k]            # INT32 accumulation
Y[m,n] = BF16(I[m,n] * s_x[m] * s_w[n])  # FP32 dequant
```

At M=1 the historical path uses BF16 activations with INT8 weights (W8A16), FP32
accumulation, and a BF16 output. M is the current linear-operation token-row count, not a
strict decode/prefill label.

## Why TP2 Down scales are not globally equivalent

Gate-Up splits output rows, so each local row retains the original output-channel scale.
Down splits the K dimension, so each rank observes a different half of the activation and
computes a different local per-token activation maximum. The rank-local Down activation
scale and weight scale are therefore not numerically identical to a single global Down
scale. The outer AllReduce restores the full output but does not undo this quantization
error.

## Public dependency boundary

The overlay does not rewrite the two single-GPU kernels. It imports
`exp015_dual_path.w8_decode` and `exp017_w8a8_prefill.quantize_activations` through
`E5L_ROOT`. Exact dependency paths, hashes, environment variables and the CPU-only
`check_env.py` preflight are documented in
[`../tensor_parallel/DEPENDENCIES.md`](../tensor_parallel/DEPENDENCIES.md). The overlay's
`sitecustomize.py` exits the interpreter on a hash mismatch and must not be installed
globally.

## Evidence and limits

- W8 is not lossless. The R6 `quality_matrix.csv` (A-grade) records TP2 BF16 **59/64**
  vs TP2 W8 **57/64** on the frozen ChartQA cohort; the per-case delta is three lost and
  one gained. This is not general model quality.
- The same-G16 pure-W8 comparison is C=8 **230.1965 → 302.6170 tok/s** and C=16
  **322.9091 → 393.5454 tok/s**, with 18/20 performance-gate combinations passing.
- W8A16 vs W8A8 is a shape-dependent dispatch, not an INT8 communication path.
- The TP2 W8 memory reduction is **8.49 → 5.96 GiB model loading per rank** with logical
  KV **142,384 → 179,232 tokens**; R6 logs support these values (A-grade). The W8 loading
  time was about 47 s versus about 8 s for BF16 because quantization happens during load.
- The original TP W8 overlay is included under `tensor_parallel/overlay/`; it is a runtime
  adapter, not a portable standalone engine. Its public files retain the original hashes;
  the R7 supervisor reference, not the overlay, has the provenance-header/whitespace edit.
