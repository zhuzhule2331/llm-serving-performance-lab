# CUTLASS INT8 backend

## Role

CUTLASS is the large-M candidate in the hybrid family. It is not the B2
serving backend and is not part of the 58.3%/50.3% attribution. The bridge is
an integration layer around CUTLASS's SM80 INT8 GEMM; the project does not
claim ownership of CUTLASS itself.

## Configuration

The validated lab defines:

```cpp
using Epilogue = cutlass::epilogue::thread::LinearCombinationClamp<
    int32_t, 4, int32_t, int32_t>;

template<int TM, int WM, int STAGES>
using GemmConfig = cutlass::gemm::device::Gemm<
    int8_t, cutlass::layout::RowMajor,       // A [M,K]
    int8_t, cutlass::layout::ColumnMajor,    // W [N,K], interpreted as B [K,N]
    int32_t, cutlass::layout::RowMajor,      // D [M,N]
    int32_t,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<TM, 128, 64>,   // CTA tile
    cutlass::gemm::GemmShape<WM, 64, 64>,    // warp tile
    cutlass::gemm::GemmShape<16, 8, 32>,     // MMA
    Epilogue,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    STAGES
>;

using GemmLarge = GemmConfig<128, 64, 3>;  // CTA 128x128x64, warp 64x64x64
using GemmSmall = GemmConfig<64, 32, 4>;   // CTA 64x128x64, warp 32x64x64
```

A is row-major `[M,K]`; W is row-major `[N,K]` and is passed as a column-major
B `[K,N]` so no explicit transpose is required. The GEMM output is INT32. The
CUTLASS main GEMM does **not** apply `sx`/`sw` or write BF16; the Python
wrapper runs a separate FP32 epilogue and stores BF16. The caller owns the
INT32 output tensor `D`; the CUTLASS workspace pointer is a different object
and is zero for this split-K=1 configuration.

## C ABI bridge

[`kernels/cutlass/cutlass_bridge.cu`](../kernels/cutlass/cutlass_bridge.cu)
includes the validated lab source with `main` renamed, then exposes:

```c
void* gemm_create(int kind, int m, int n, int k,
                  void* a, void* w, void* d, void* stream, int* error);
int   gemm_run(void* handle, void* stream);
void  gemm_destroy(void* handle);
```

- `kind=0` selects `GemmLarge`; `kind=1` selects `GemmSmall`.
- The bridge checks `can_implement`.
- The split-K=1 configuration is required to have zero workspace.
- `initialize` receives the caller's stream.
- The host handle owns the CUTLASS op object only; CUDA buffers are caller-owned.
- `gemm_run` checks `cudaGetLastError` in addition to the CUTLASS status.

The exact ABI is mirrored in [`repro/abi.py`](../repro/abi.py).

## Correctness

[`kernels/cutlass/validated_cutlass_lab.cu`](../kernels/cutlass/validated_cutlass_lab.cu)
generates deterministic INT8 inputs on GPU and reconstructs an INT64/INT32
CPU reference. It covers:

- small matrices with exhaustive CPU comparison;
- larger matrices with 257 sampled output positions plus tile-boundary
  indices;
- random and extreme-value patterns;
- eager and CUDA Graph replay;
- a separate CUTLASS LARGE vs SMALL full-output equality check.

The archived correctness table is
[`results/kernel/cutlass_correctness.csv`](../results/kernel/cutlass_correctness.csv).
The CSV contains checks per shape/protocol; repeated shape checks are not
independent samples.

## Dispatch boundary

The B4 policy can route M≥2 to Triton or CUTLASS Small/Large. The per-M
policy is a static JSON snapshot, not a learned controller. A fast local
microbenchmark does not automatically win the serving comparison; B4 has some
C=1 TPOT improvements but loses high-load goodput in the measured runs.

## Build

CUTLASS headers are not vendored. The pinned include directory is an external
dependency. The release candidate provides a CMake option:

```sh
cmake -S . -B build/cmake \
  -DQWEN3VL_BUILD_CUTLASS=ON \
  -DCUTLASS_INCLUDE_DIR=/path/to/cutlass/include
cmake --build build/cmake --parallel 2
```

The historical actual CUTLASS commit/tag was not recovered in a form that can
be installed automatically. No local CUTLASS build was performed in this
review environment, so the CUTLASS target is **NOT_TESTED**.

## Limits

- The 16×8×32 MMA is SM80; there is no WGMMA/TMA claim for the RTX 3090.
- The INT32 output plus separate epilogue can add memory traffic.
- The bridge assumes the caller's buffers are live for the entire asynchronous
  GEMM and Graph replay.
- The CUTLASS upstream license/NOTICE must be handled as an external
  dependency; see [`license_review.md`](license_review.md).
