# CUDA W8A16 kernels

## Why a dedicated small-M path

At M=1 the MLP is a matrix-vector product. Weight bytes dominate; each BF16
weight is used for one activation element. Increasing occupancy cannot remove
the DRAM read of the full projection. The historical NCU work measured a
small-M case at a high fraction of DRAM throughput, which is why the useful
question became “reduce bytes and launch/submission overhead,” not “add more
warps.”

## Evolution represented by the snapshots

| Stage | Source | Design question |
|---|---|---|
| V0 | `kernels/cuda/w8_backend.cu` | one thread per output; scalar loop |
| V1 | `kernels/cuda/w8_backend.cu` | block reduction over K |
| V2 | `kernels/cuda/w8_backend.cu` | warp shuffle + shared partials |
| V3 | `kernels/cuda/w8_backend.cu` | one warp per output row |
| V4/V5 | `kernels/cuda/w8_backend.cu` | Chunk16, four accumulators, scalar vs vector load |
| V6 family | `repro/cuda/w8_v6*.cu` | chunk/ILP/warp mapping and occupancy experiments |
| V7 | `kernels/cuda/w8_v7.cu` | two-warp Gate/Up + BF16-rounded SiLU×Up |

The files are historical snapshots; some have experimental launch wrappers and
comparison helpers. The bundle does not claim that every variant is a
production backend.

## V7 Gate/Up fusion

V7 computes one intermediate output per block:

- Warp 0 handles the Gate row; warp 1 handles the Up row.
- Each warp uses a 16-byte weight chunk and 16 BF16 activation elements per
  lane step.
- Four FP32 accumulators break the dependency chain.
- A warp shuffle reduces the lane partials.
- Lane 0 multiplies by the per-output-channel scale and rounds to BF16.
- Thread 0 applies the original `SiLU(g) * u` boundary after a block barrier.

The exact source is [`kernels/cuda/w8_v7.cu`](../kernels/cuda/w8_v7.cu).
The C ABI checks pointers and 16-byte/4-byte alignment, casts the supplied
`void*` to the current `cudaStream_t`, launches exactly `12288` blocks with 64
threads, and returns `cudaGetLastError()`.

### Important boundary

V7 is **not** a complete MLP in one kernel. Down remains a separate V6C GEMV.
The fusion boundary is Gate/Up + SwiGLU, and the output is a BF16 intermediate
of shape `[12288]` for M=1. The separate Down kernel is why the project can
talk about Gate/Up fusion without overstating the implementation.

## Microbenchmark evidence

The 05-FINAL PACED table contains the candidate peak, not a universal policy:

| M | BF16 µs | fastest candidate | µs | ratio |
|---:|---:|---|---:|---:|
| 1 | 494.589 | A16_V7 | 180.582 | 2.74× |
| 4 | 479.437 | A8_SS | 262.554 | 1.83× |
| 32 | 520.442 | A8_TS | 262.451 | 1.98× |
| 96 | 1,049.190 | A8_SS | 327.680 | 3.20× |
| 192 | 1,870.643 | A8_SL | 532.838 | 3.51× |
| 256 | 2,082.253 | A8_LL | 620.288 | 3.36× |

The final dispatch is **not** “always pick the fastest cell.” It uses a
conservative M/Tile policy and falls back for untested shapes. The A8_SL
3.51× point is a candidate microbenchmark, not the final M=192 deployment
choice. See [`results/kernel/shape_dispatch.csv`](../results/kernel/shape_dispatch.csv).

## Profiling observations

NCU measurements in `results/kernel/06b_ncu.csv` cover separate Gate/Up and
Down kernels. A representative Gate-Up V6C measurement is 855.275 GB/s,
while the Triton Gate-Up measurement is 844.268 GB/s. These are specific
profiled kernels, not a whole-model bandwidth or the V7 end-to-end number.
The practical conclusion was that the kernel was already near the measured
DRAM roof; adding occupancy was less valuable than reducing traffic,
submission overhead, and redundant work.

The separate LM Head probe has its own NCU records and is documented in
[`lm_head_kernel.md`](lm_head_kernel.md).

## Build and ABI

The native libraries are:

| Library | Source | Exported ABI |
|---|---|---|
| `libw8_backend.so` | `kernels/cuda/w8_backend.cu` | `w8_launch` |
| `libw8_v7.so` | `kernels/cuda/w8_v7.cu` | `w8_v7_launch`, `swiglu_launch` |
| `libw8_v6c.so` | `repro/cuda/w8_v6c.cu` | `w8_v6c_launch`, `w8_v6c_occupancy` |

The contract is also encoded in [`repro/abi.py`](../repro/abi.py). A build
that produces the wrong symbol fails the CPU audit before any GPU execution.
The `repro/build.py` path remains the historical-compatible build recipe; the
CMake file is a packaging addition.

## Limits

- Only sm_86 is targeted.
- V7 assumes the exact Qwen3-VL MLP dimensions.
- The source checks alignment but relies on the caller to supply CUDA-valid
  allocations and a live stream.
- No local GPU correctness run was performed in this review environment; the
  historical results are not a fresh device test.
- The 855 GB/s profile is not a general bandwidth peak and must not be used to
  infer full-model throughput.
