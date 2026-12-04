# Qwen3-VL Single-GPU Inference Optimization

**Selective INT8 MLP residency, shape-aware CUDA/Triton/CUTLASS kernels, vLLM runtime integration, and SLO-aware serving on an RTX 3090.**

This is a personal AI Infra engineering research project. The question is not
"can an 8B VLM run on one 24 GB GPU?" It is:

- how much MLP weight traffic can be removed without changing attention or the
  LM head;
- when a small-M decode kernel beats a Tensor-Core GEMM;
- how to prove that a quantized runtime is actually on the CUDA Graph path;
- how scheduling changes affect **offered** SLO goodput once rejection is
  counted.

Historical GPU measurements and local verification are deliberately separate.
The repository contains recoverable source snapshots, aggregate evidence, a
model-free CPU audit, and a clean-room reproduction harness. It is not a
production cluster deployment. Licensing and third-party boundaries are
documented in [LICENSE](LICENSE), [NOTICE](NOTICE), and
[license review](docs/license_review.md).

<!-- LATENCY_BENCHMARK_BEGIN -->

## Latency and throughput

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TEXT C1 | 68.51 → 60.00 | 73.10 → 60.87 | 26.06 → 16.13 | 27.37 → 16.25 | 1293.94 → 815.77 | 1356.92 → 824.21 | 37.074 → 58.682 |
| TEXT C4 | 95.39 → 75.94 | 106.78 → 84.24 | 25.77 → 16.92 | 27.91 → 17.15 | 1304.71 → 871.18 | 1418.35 → 883.16 | 144.832 → 218.998 |
| TEXT C8 | 145.87 → 98.22 | 163.71 → 100.64 | 26.69 → 17.75 | 27.54 → 17.85 | 1401.86 → 932.71 | 1411.00 → 938.68 | 273.533 → 411.075 |
| IMAGE C1 | 88.13 → 61.48 | 88.36 → 62.20 | 24.88 → 15.97 | 24.93 → 16.01 | 859.12 → 556.79 | 861.18 → 558.37 | 37.273 → 57.469 |
| IMAGE C4 | 215.21 → 119.44 | 225.03 → 128.65 | 25.81 → 16.73 | 29.40 → 17.28 | 1012.22 → 636.68 | 1079.89 → 647.85 | 124.396 → 199.622 |

09C2 B1 → B2, same Compile + CUDA Graph; TEXT 48 and IMAGE 32 output tokens. P95 is descriptive. Workload lengths (closed_loop.csv): TEXT 33.62 input / 48 output tokens per request; IMAGE 95.00 / 32. 09C2 = 490 formal requests (5 arms), 09C3 = 294 (3 arms); 49 requests per arm-block.

[Full latency evidence](docs/latency_benchmark.md) · [Per-round and Final Auto](docs/latency_rounds.md) · [Open-loop and SLO](docs/latency_open_loop.md)

<!-- LATENCY_BENCHMARK_END -->

## Results at a glance

### 1. End-to-end serving pair (09C2)

**B1 BF16 with Compile + CUDA Graph** versus **B2 Dynamic Triton W8 with the
same Compile + Graph configuration**, two reversed service rounds.

| Metric | B1 BF16 Graph | B2 Dynamic W8 Graph | Change |
|---|---:|---:|---:|
| TEXT output throughput, C=1 | 37.074 tok/s | 58.682 tok/s | **+58.3%** |
| TEXT output throughput, C=8 | 273.533 tok/s | 411.075 tok/s | **+50.3%** |
| Model-loading memory | 16.65 GiB | 11.59 GiB | **−30.4%** |
| KV token capacity at startup | 9,600 | 46,400 / 46,384 | **≈4.83×** |

The 58.3%/50.3% attribution belongs to **B2 Triton W8A16/W8A8**, not to CUDA
V7 or CUTLASS. KV capacity is token capacity, not request concurrency.
Evidence: [`closed_loop.csv`](results/serving/closed_loop.csv),
[`runtime_memory.csv`](results/serving/runtime_memory.csv).

### 2. Single-MLP kernel microbenchmark (PACED)

| Shape | BF16 | Best observed candidate | Speedup | Meaning |
|---|---:|---:|---:|---|
| M=1, K=4096 | 494.589 µs | 180.582 µs, A16_V7 | **2.74×** | shape-specific candidate |
| M=192 | 1,870.643 µs | 532.838 µs, A8_SL | **3.51×** | candidate peak, not final policy |

This is one MLP, not end-to-end inference. The runtime uses a conservative
dispatch rather than the per-shape maximum. Evidence:
[`shape_dispatch.csv`](results/kernel/shape_dispatch.csv), design:
[`docs/kernel_design.md`](docs/kernel_design.md).

### 3. SLO-aware serving (JOINT-02)

A 2×2×2 factorial crosses W8/BF16, token budget 8192/2048, and
native/cap4 admission. J0/J4/J7 are different operating points.

| Point | Window goodput | Offered SLO | Rejected | Timeouts |
|---|---:|---:|---:|---:|
| J0: BF16 / 8192 / native | 0.20 req/s | 10% (16/160) | 0 | 20 |
| J4: W8 / 2048 / native | 1.60 req/s | 85% (136/160) | 0 | 0 |
| J7: W8 / 2048 / cap4 | 1.6125 req/s | 83.125% (133/160) | 27/160 | 0 |

J7's 8.06× window-goodput ratio over J0 includes **27/160 active
rejections**. J4 is the zero-rejection alternative. These are 40 s windows,
not long-term capacity. Evidence: [`joint02.csv`](results/serving/joint02.csv),
protocol: [`docs/benchmark_protocol.md`](docs/benchmark_protocol.md).

### 4. Separate LM Head kernel probe

This is an independent single-kernel experiment, not an MLP or serving result.

| Same-process probe | Median | Ratio |
|---|---:|---:|
| BF16 `torch.mm`, 151936×4096 | 2.244608 ms | — |
| INT8 V2 GEMV | 1.459128 ms | BF16/V2 = 1.538× |
| INT8 vec4 GEMV | 1.039640 ms | BF16/vec4 = **2.159×** |

V2/vec4 = **1.403×** isolates the INT8 backend change more directly; BF16/vec4
also includes precision and implementation differences. NCU global-load
instructions: **39,047,552 → 9,875,840** (**−74.708%**), while all three
variants read about **623 MB** of DRAM. This is an instruction-count result,
not a DRAM-byte reduction. It used a synthetic BF16-rounded activation, 12
rounds × 64 iterations, and has not been independently rerun here. See
[`docs/lm_head_kernel.md`](docs/lm_head_kernel.md).

## Architecture

### Transformer block: residual and normalization order

The optimized boundary is inside the language decoder. The diagram uses the
Qwen3-style pre-norm block: normalization precedes attention and MLP, and each
sublayer output is added to its input by a residual connection.

```mermaid
flowchart TB
    X[hidden states x] --> N1[RMSNorm]
    N1 --> A[Self-attention<br/>paged KV cache]
    A --> R1[Add residual]
    X --> R1
    R1 --> H[post-attention hidden]
    H --> N2[RMSNorm]
    N2 --> M[Language MLP]
    M --> R2[Add residual]
    H --> R2
    R2 --> Y[next hidden state]
```

The MLP itself is `Gate/Up → SiLU×Up → Down`; the implementation may fuse
Gate/Up and SwiGLU, but Down remains a separate kernel in the V7 path. Verify
the exact pre-norm/residual implementation against the pinned Qwen3-VL source;
this diagram is not a substitute for that model code.

### MLP backend dispatch: B2, B4, B5, B6

`M` is the **token-row count of the current matrix multiplication**. It is not
a synonym for "decode", not a request count, and not the active-request
concurrency. Graph padding and batching can change it.

```mermaid
flowchart TD
    P[Language MLP projection] --> B2[B2: Linear-level post-load/apply hook]
    B2 --> B2A[M=1: Triton W8A16<br/>INT8 W + BF16 X + FP32 accumulation]
    B2 --> B2B[M>1: Triton dynamic W8A8<br/>INT32 accumulation + FP32 dequant]
    B2 --> B2C[General recommended backend<br/>09C2 end-to-end result]

    P --> B4[B4: Hybrid MLP Custom Op]
    B4 --> B4A[M=1: CUDA V7 Gate/Up + separate V6C Down]
    B4 --> B4B[M>1: shape policy<br/>Triton / CUTLASS Small / Large]

    P --> B5[B5: Hybrid MLP Custom Op]
    B5 --> B5A[M=1: CUDA V7 + V6C]
    B5 --> B5B[M>1: Triton A8_TT]

    P --> B6[B6: experimental]
    B6 --> B6X[Real graph coverage failed<br/>excluded from backend ranking]
```

Important distinctions:

- **B2** is the general recommended backend and the arm behind the +58.3% /
  +50.3% result. It does **not** call CUDA V7.
- **B4** is the only arm that combines V7 Gate/Up/SwiGLU with a separate Down
  kernel at M=1; its larger-M path is a shape-specific Triton/CUTLASS policy.
- **B5** is a comparison arm using V7 at M=1 and A8_TT at larger M.
- **B6** is excluded; an HTTP-successful service is not evidence that the
  intended graph captured the intended kernel.
- CUTLASS emits an **INT32** accumulator. The FP32 scale dequantization and
  BF16 store are a separate epilogue path, not fused into the CUTLASS main
  GEMM. See [`docs/cutlass_backend.md`](docs/cutlass_backend.md).

### Quantization and accumulation

| Path | Weight | Activation | Accumulation | Output |
|---|---|---|---|---|
| W8A16 decode | INT8, per-output-channel | BF16 | **FP32** | BF16 |
| W8A8 prefill/large M | INT8, per-output-channel | INT8, per-token | **INT32** | FP32 dequant → BF16 |

The model is **selectively** quantized on the language MLP. Attention, the
vision tower, and the LM head remain in their original paths. This is not
full-model INT8 and not a lossless claim. See
[`docs/quantization.md`](docs/quantization.md).

### Serving wrapper, not a vLLM scheduler rewrite

The admission policies are implemented at the **client / load-generator
admission entry**, around the existing vLLM scheduler. Fixed cap, adaptive
TTFT feedback, and cost-weighted admission are experiment wrappers; they do
not rewrite vLLM's internal scheduler. Native vLLM batching, paged KV, and
chunked prefill remain the underlying service path. See
[`docs/serving_scheduler.md`](docs/serving_scheduler.md).

## Read by focus

### GPU Kernel Engineering

- CUDA V0–V7 and V6 family: [`kernels/cuda/`](kernels/cuda/), [`docs/cuda_kernel.md`](docs/cuda_kernel.md)
- Triton grouped-tile W8A8: [`docs/triton_kernel.md`](docs/triton_kernel.md)
- CUTLASS bridge and INT32 output: [`docs/cutlass_backend.md`](docs/cutlass_backend.md)
- V7 source: [`kernels/cuda/w8_v7.cu`](kernels/cuda/w8_v7.cu)

### Inference Runtime & Compiler

- Quantization/residency: [`docs/quantization.md`](docs/quantization.md)
- Custom Op / FakeTensor / graph audit: [`docs/runtime_integration.md`](docs/runtime_integration.md)
- B2 hook: [`integration/vllm/dynamic/mlp_w8_pilot/__init__.py`](integration/vllm/dynamic/mlp_w8_pilot/__init__.py)
- Portable harness: [`repro/`](repro/), [`repro/plugin.py`](repro/plugin.py)

### Serving Performance & Scheduling

- Protocol and SLO accounting: [`docs/serving_scheduler.md`](docs/serving_scheduler.md)
- Factorial table: [`results/serving/joint02.csv`](results/serving/joint02.csv)
- Final Auto review: [`docs/final_auto_review.md`](docs/final_auto_review.md)
- Negative results: [`docs/failure_analysis.md`](docs/failure_analysis.md)

## Quick start

Python 3.11+ is required (the audit uses `tomllib`).

```sh
python3 -B tests/audit_release.py
python3 -B -m unittest discover -s repro/tests -v
python3 -B -m repro build --target v7 --dry-run
python3 -B -m repro serve --backend b2 --mode graph --dry-run
```

The CPU audit is standard-library-only and does not import torch, Triton,
vLLM, or CUDA. It checks 185 release-controlled files, 65 source snapshots,
130 evidence references, claim arithmetic, links, and sensitive patterns.

### Native host build

```sh
bash scripts/build/build_native.sh
```

This is a new CMake packaging layer, not a recovered historical build. It
compiles `libw8_backend.so`, `libw8_v7.so`, and `libw8_v6c.so` for sm_86
without creating a CUDA context. The optional CUTLASS target requires a
pinned include tree:

```sh
cmake -S . -B build/cmake \
  -DQWEN3VL_BUILD_CUTLASS=ON \
  -DCUTLASS_INCLUDE_DIR=/path/to/cutlass/include
cmake --build build/cmake --parallel 2
```

### GPU commands

GPU correctness, CUTLASS compile/run, vLLM service, and full benchmarks are
**NOT_TESTED** in this workspace. Follow
[`docs/reproducibility.md`](docs/reproducibility.md) and the companion server
verification package before using a shared GPU. Do not run these commands on
a server with an active training or inference workload.

## Reproducibility status

| Check | Status |
|---|---|
| Historical GPU results | AVAILABLE with aggregate evidence |
| Source snapshots | 65 verified against private archive |
| Raw evidence references | 130 |
| CPU audit | PASS on 185 files |
| Offline tests | 9/9 PASS |
| Native host build | PASS for three targets |
| ABI symbols | PASS |
| CUDA device correctness | NOT_TESTED |
| vLLM integration | NOT_TESTED |
| CUTLASS compile | NOT_TESTED (no pinned headers locally) |
| Full benchmark rerun | NOT_RUN |
| Current Final Auto | 24/24 report-level; 588 / 384 / 1,920 |
| Unlocked Final Auto | 11/24 snapshot; 1 RUNNING, 12 NOT_RUN |
| 48-task two-batch acceptance | NOT CLAIMED |

## Limitations and decision points

- One RTX 3090, WSL2, 220 W class environment; no multi-GPU/NCCL/RDMA result.
- 64 frozen ChartQA cases are a regression screen, not population evidence.
- The 3.51× A8_SL point is a microbenchmark candidate, not the final policy.
- J7's 8.06× is not free: it rejects 27/160 offered requests.
- The unlocked batch is incomplete; do not read it as a second 24/24.
- LM Head 2.159× is separate from the MLP serving result.
- Historical source snapshots are not all independently reconstructed; see
  [`docs/source_provenance.md`](docs/source_provenance.md).
- The project uses a non-commercial research/portfolio license; third-party
  components, models, and datasets retain their own terms.

## License and Usage

This repository is a personal AI infrastructure research project intended for non-commercial learning, academic research, technical discussion, and portfolio demonstration.

Commercial use of the author's original code and materials is not permitted without prior written authorization.

Third-party components remain subject to their respective licenses. Nothing in this repository restricts rights independently granted by those licenses.

Historical benchmark results are provided for research and reference purposes and do not constitute production performance guarantees.

Copyright © 2026 zhuzhule2331.

## Deeper reading

- [Architecture and source map](docs/architecture.md)
- [Performance report](docs/performance_report.md)
- [Optimization history and negative results](docs/optimization_history.md)
- [Numerical correctness](docs/numerical_correctness.md)
- [Claim-to-evidence map](docs/claims_and_evidence.md)
- [Source provenance](docs/source_provenance.md)
- [Limitations](docs/limitations.md)
- [License review](docs/license_review.md)
- [Third-party licenses](THIRD_PARTY_LICENSES.md)
- [Dependency versions](dependency_versions.md)

[中文说明](README_CN.md)
