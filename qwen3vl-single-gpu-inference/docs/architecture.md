# Architecture and source map

This page separates the real execution path from the backend candidates. The
diagrams are explanatory; they do not claim that the private historical
controller or every raw experiment is present.

## 1. End-to-end request and decoder block

The optimized boundary is the language MLP. Attention, the vision tower, and
the LM head remain in their original paths in the measured B2/B4/B5 runs.

```mermaid
flowchart TD
    A[HTTP request] --> B[Tokenizer + image processor]
    B --> C[Vision encoder + multimodal merge]
    C --> D[vLLM scheduler]
    D --> E[Decoder layer stack]
    E --> F[LM head / sampling]
    F --> G[SSE stream]

    subgraph L[Qwen3-style pre-norm decoder block]
        X[hidden x] --> N1[RMSNorm]
        N1 --> AT[Self-attention + paged KV]
        AT --> R1[Add residual x]
        X --> R1
        R1 --> H[post-attention hidden]
        H --> N2[RMSNorm]
        N2 --> MLP[Language MLP]
        MLP --> R2[Add residual H]
        H --> R2
        R2 --> Y[next hidden]
    end
```

The exact model source should be checked against the pinned Qwen3-VL release;
the diagram is the standard pre-norm/RMSNorm residual order, not a substitute
for the model implementation. The MLP is `Gate/Up → SiLU×Up → Down`.

## 2. Backend dispatch is not a single M=1 path

`M` is the token-row count of the current matrix multiplication. It is not a
request count, not all decode work, and not service concurrency. CUDA Graph
padding and batching can change it.

```mermaid
flowchart TD
    P[Language MLP projection] --> B2[B2]
    B2 --> B2H[Linear-level post-load/apply hook]
    B2H --> B2A[M=1: Triton W8A16<br/>INT8 weight + BF16 activation + FP32 accumulation]
    B2H --> B2B[M>1: Triton dynamic W8A8<br/>INT32 accumulation + FP32 dequant]
    B2 --> B2S[General recommended backend<br/>09C2 +58.3%/+50.3%]

    P --> B4[B4]
    B4 --> B4C[Hybrid MLP Custom Op]
    B4C --> B4A[M=1: CUDA V7 Gate/Up/SwiGLU<br/>+ separate V6C Down]
    B4C --> B4B[M>1: shape policy<br/>Triton / CUTLASS Small / Large]

    P --> B5[B5]
    B5 --> B5C[Hybrid MLP Custom Op]
    B5C --> B5A[M=1: CUDA V7 + V6C]
    B5C --> B5B[M>1: Triton A8_TT]

    P --> B6[B6: experimental]
    B6 --> B6X[Real graph coverage failed<br/>excluded from final ranking]
```

| Arm | Integration | M=1 | M>1 | Status |
|---|---|---|---|---|
| B2 | Linear-level post-load/apply hook | Triton W8A16 | Triton dynamic W8A8 | general recommended backend |
| B4 | Hybrid MLP Custom Op | CUDA V7 + V6C Down | shape policy: Triton/CUTLASS | low-M candidate; not high-load winner |
| B5 | Hybrid MLP Custom Op | CUDA V7 + V6C Down | Triton A8_TT | comparison arm |
| B6 | experimental | — | — | excluded after graph coverage failure |

**B2 is not CUDA V7.** The 09C2 end-to-end result is a B1 BF16 vs B2 Dynamic
Triton comparison. B4/B5 are separate backend candidates and must not inherit
the B2 gain.

## 3. Weight residency

Qwen3-VL text side:

- hidden `H=4096`;
- intermediate `I=12288`;
- 36 language layers;
- fused Gate/Up `[24576,4096]` and Down `[4096,12288]` per layer;
- 72 physical MLP projections.

```mermaid
sequenceDiagram
    participant V as vLLM weight loader
    participant H as post-load hook
    participant Q as INT8 buffers
    participant M as meta parameter
    V->>H: process_weights_after_loading(layer)
    H->>H: select language MLP by prefix + shape
    H->>Q: per-output-channel INT8 weight + FP32 scale
    H->>Q: register non-persistent buffers
    H->>M: replace BF16 parameter with meta tensor
    H-->>V: continue original loader
    Note over Q,M: BF16 storage can be released<br/>only when the execution path is proven safe.
```

A meta parameter has no data. An unsupported input must fail closed rather
than silently read BF16. See [`quantization.md`](quantization.md).

## 4. Accumulation semantics

| Path | Weight | Activation | Accumulator | Output |
|---|---|---|---|---|
| W8A16 | INT8 per-output-channel | BF16 | **FP32** | BF16 |
| W8A8 | INT8 per-output-channel | INT8 per-token | **INT32** | FP32 dequantization → BF16 |

Do not describe W8A16 as INT32 accumulation. Do not describe W8A8 as FP32
accumulation. The integer accumulator is only the W8A8 dot product; the
epilogue changes it to FP32 for scaling.

## 5. CUDA V7

V7 fuses Gate/Up and SwiGLU, but Down remains a separate V6C kernel.

```mermaid
flowchart LR
    X[BF16 x] --> W0[Warp 0: Gate row]
    X --> W1[Warp 1: Up row]
    W0 --> L0[packed INT8 + BF16 load]
    W1 --> L1[packed INT8 + BF16 load]
    L0 --> A0[4 FP32 accumulators + warp shuffle]
    L1 --> A1[4 FP32 accumulators + warp shuffle]
    A0 --> R0[BF16 Gate row]
    A1 --> R1[BF16 Up row]
    R0 --> S[thread 0: SiLU(g) * u<br/>BF16 boundary]
    R1 --> S
    S --> MID[BF16 intermediate]
    MID --> DOWN[separate V6C Down GEMV]
```

Source: [`kernels/cuda/w8_v7.cu`](../kernels/cuda/w8_v7.cu). It is not a
single-kernel complete MLP.

## 6. Triton W8A8

```mermaid
flowchart LR
    X[BF16 x] --> QX[per-token activation quantization]
    W[INT8 W + FP32 scale] --> T[grouped BM x BN x BK tile]
    QX --> T
    T --> I[INT32 accumulator]
    I --> E[FP32 dequant: acc * sx * sw]
    E --> Y[BF16 output]
```

The dynamic variant marks `M` with `do_not_specialize`. See
[`triton_kernel.md`](triton_kernel.md).

## 7. CUTLASS bridge

```mermaid
flowchart LR
    A[INT8 A: M x K row-major] --> C[SM80 INT8 MMA 16x8x32]
    W[INT8 W: N x K row-major<br/>as B: K x N col-major] --> C
    C --> D[INT32 output tensor<br/>caller-owned]
    D --> E[separate FP32 scale epilogue<br/>sx * sw]
    E --> F[BF16 output]
```

The CUTLASS main GEMM emits INT32. FP32 scale dequantization and BF16 store
are performed by the separate epilogue path. The CUTLASS workspace is not the
same object as the caller-owned INT32 output tensor. See
[`cutlass_backend.md`](cutlass_backend.md).

## 8. Custom Op and graph audit

```mermaid
flowchart TD
    F[functional dispatch_mlp] --> O[opaque Custom Op]
    O --> S{select backend by M}
    S --> V7[V7 CUDA path]
    S --> T8[Triton path]
    S --> CL[CUTLASS path]
    F --> FT[FakeTensor metadata implementation]
    FT --> G[CUDA Graph capture/replay]
    O --> G
    G --> A[PID + SHA + projection coverage + graph marker]
```

A FakeTensor implementation proves metadata behavior, not numerical
correctness. An HTTP-successful request does not prove the intended graph was
captured. B6 failed that real-path gate. See
[`runtime_integration.md`](runtime_integration.md).

## 9. Serving admission location

```mermaid
flowchart LR
    A[open-loop arrival generator] --> B[client-side admission wrapper]
    B -->|reject| R[offered denominator]
    B -->|admit| C[vLLM native scheduler]
    C --> D[paged KV + chunked prefill]
    D --> E[SSE completion events]
    E --> F[TTFT / TPOT / content gap / E2E]
    F --> G[SLO + window/cohort goodput]
```

Fixed cap, adaptive TTFT feedback, and cost-weighted admission are
client/load-generator wrappers around the existing vLLM scheduler. They do not
rewrite vLLM's internal scheduler. See
[`serving_scheduler.md`](serving_scheduler.md).

## 10. Source map

- B2 hook: [`integration/vllm/dynamic/mlp_w8_pilot/__init__.py`](../integration/vllm/dynamic/mlp_w8_pilot/__init__.py)
- dynamic Triton: [`integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py`](../integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py)
- B4/B5 adapter: [`integration/vllm/hybrid/hybrid_adapter.py`](../integration/vllm/hybrid/hybrid_adapter.py), [`hybrid_entry.py`](../integration/vllm/hybrid/hybrid_entry.py)
- CUDA V7: [`kernels/cuda/w8_v7.cu`](../kernels/cuda/w8_v7.cu)
- CUTLASS: [`kernels/cutlass/cutlass_bridge.cu`](../kernels/cutlass/cutlass_bridge.cu)
- portable harness: [`repro/`](../repro/)
- serving controller: [`scripts/kernel01_final_auto.py`](../scripts/kernel01_final_auto.py)
