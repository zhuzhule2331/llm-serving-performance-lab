# Tensor Parallel TP2

## Shapes and source

The actual R7 TP2 contract records:

| Projection | Full shape | Local shape | Parallel type |
|---|---:|---:|---|
| Gate-Up fused | `[24576, 4096]` | `[12288, 4096]` | column |
| Down | `[4096, 12288]` | `[4096, 6144]` | row |

The overlay under `overlay/` is the actual R7 runtime adapter (with a provenance header only
on the supervisor reference; the overlay files are copied without semantic edits). It:

- selects `gate_up_proj` and `down_proj` by prefix and exact local shape;
- quantizes each local output row with INT8 weights and FP32 scales;
- dispatches M=1 W8A16 and M>1 W8A8;
- optionally replaces the BF16 parameter with a meta tensor after release;
- leaves the outer row-parallel AllReduce unchanged.

The `e5j_generated_kernels.py` file is the actual generated Triton W8A8 kernel source
included in the R7 archive. It is not run by the CPU tests.

## Runtime dependencies

The overlay imports `exp015_dual_path.w8_decode` and
`exp017_w8a8_prefill.quantize_activations` from the companion single-GPU project. It
does not reimplement those kernels. Exact paths, hashes and environment variables are
in [`DEPENDENCIES.md`](DEPENDENCIES.md).

`check_env.py` is new CPU-only preflight code; it does not import torch or vLLM:

```bash
cd multi_gpu
python tensor_parallel/check_env.py --json
```

A mismatch makes it fail, but a pass is not a GPU test. Never add the overlay's
`sitecustomize.py` to a global `PYTHONPATH`; it exits the process on a hash mismatch.

## Scale caveat

Gate-Up splits output rows, so each local row has the original output-channel scale. Down
splits K, so each rank computes a different local activation maximum; its rank-local
activation scale and weight scale are not numerically equivalent to a global Down scale.
The outer AllReduce restores the output but not the quantization error.

## CPU helper

`shapes.py` computes the local shape algebra, 72 projections per rank, INT8 weight bytes,
and scale counts. It does not import torch.

```bash
cd multi_gpu
PYTHONPATH=. python - <<'PY'
from tensor_parallel.shapes import tp2_shapes, scale_equivalence_note
print(tp2_shapes())
print(scale_equivalence_note())
PY
```

## Evidence

R6 raw archive: per-rank model loading **8.49 → 5.96 GiB**, logical KV
**142,384 → 179,232**, quality TP2 BF16 **59/64** vs TP2 W8 **57/64**. These are A-grade
values backed by the R6 server logs and quality matrix, not new GPU measurements. Model
loading time rose from about 8 s to about 47 s because of quantization work; the memory
value is not a latency improvement. The R7 TP2 W8 G32 saturation task was skipped due
to stale telemetry.
