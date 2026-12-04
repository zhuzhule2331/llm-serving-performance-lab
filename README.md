<!-- QWEN3VL_FEATURED_BEGIN -->

# LLM Serving & GPU Performance Engineering Lab

Personal AI infrastructure research covering GPU kernel engineering,
quantization, inference runtime, compiler integration, and serving
performance optimization.

<!-- LATENCY_BENCHMARK_BEGIN -->

## Latency and throughput

| Comparison | Concurrency | Avg Input Tokens | Output Tokens | Output tok/s | TTFT P95 (ms) | TPOT P95 (ms/tok) | E2E P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single GPU B1→B2 TEXT C1 | 1 | 34.00 | 48 | 37.07 → 58.68 (+58.3%) | 73.10 → 60.87 (-16.7%) | 27.37 → 16.25 (-40.6%) | 1356.92 → 824.21 (-39.3%) |
| Single GPU B1→B2 TEXT C8 | 8 | 33.50 | 48 | 273.53 → 411.07 (+50.3%) | 163.71 → 100.64 (-38.5%) | 27.54 → 17.85 (-35.2%) | 1411.00 → 938.68 (-33.5%) |
| TP2 BF16→W8 G16 TEXT C8 | 8 | 190.03 | 32 | 230.20 → 302.62 (+31.5%) | 507.28 → 422.83 (-16.6%) | 31.63 → 23.41 (-26.0%) | 1147.88 → 877.11 (-23.6%) |
| TP2 BF16→W8 long C8 | 8 | 1221.81 | 32 | 77.34 → 99.11 (+28.1%) | 2479.66 → 2005.74 (-19.1%) | 99.55 → 78.35 (-21.3%) | 3944.89 → 3099.85 (-21.4%) |
| TP2 BF16→W8 image C8 | 8 | 474.53 | 32 | 107.41 → 122.49 (+14.0%) | 2052.39 → 1743.47 (-15.1%) | 61.50 → 58.96 (-4.1%) | 2738.08 → 2293.85 (-16.2%) |
| DP2 RR→COST G32 mixed C32 | 32 | 590.93 | 32 | 239.45 → 266.25 (+11.2%) | 2989.82 → 2439.89 (-18.4%) | 199.42 → 112.48 (-43.6%) | 7820.36 → 4823.99 (-38.3%) |

Historical aggregate results; P95 is descriptive. No cross-protocol speedup claim. DP mixed C32 median latency increases.

Scale: 452 aggregate performance rows, 28,304 formal request executions, and 18.69M cumulative input+output tokens across the 09C2, 09C3, R6 and R7 public aggregate matrices (executed workload; not a cross-pool Sample-ID de-duplicated measure).

### Benchmark Workloads

| Protocol | Workload | Avg input tokens | Fixed output tokens | Formal requests (executed) |
| --- | --- | --- | --- | --- |
| 09C2 / 09C3 | TEXT | 33.62 | 48 | 624 |
| 09C2 / 09C3 | IMAGE | 95.00 | 32 | 160 |
| R6 | text | 190.03 | 32 | 1,760 |
| R6 | long | 1221.81 | 32 | 1,760 |
| R6 | image | 474.53 | 32 | 1,760 |
| R6 | mixed | 598.66 | 32 | 1,760 |
| R7 saturation | sat_text | 328.98 | 32 | 4,096 |
| R7 saturation | sat_long | 1249.73 | 32 | 4,096 |
| R7 saturation | sat_image | 485.96 | 32 | 4,096 |
| R7 saturation | sat_mixed | 590.93 | 32 | 4,096 |

R7 saturation admission ranges in [mg04_supervisor.py.txt](multi_gpu/benchmarks/reference/mg04_supervisor.py.txt): `SAT_BINS={'sat_text':(16,512),'sat_long':(768,3500)}`; `CTX_BINS={'ctx4k':(3072,4000),'ctx8k':(6144,8100),'ctx16k':(12288,16200),'ctx32k':(24576,32600)}` (context family). These are selection (admission) bins, not measured sample minimum/maximum lengths; averages above are computed from CSV prompt totals. No cross-pool Sample-ID de-duplication is performed.

### Service-Level Objectives and Performance Gates

**Final Auto absolute SLO** (20 s windows; `scripts/kernel01_final_auto.py`; all four must hold):

| Final Auto SLO | Threshold | Window |
| --- | --- | --- |
| TTFT | ≤500 ms | 20 s |
| TPOT | ≤40 ms/token | 20 s |
| E2E | ≤3000 ms | 20 s |
| Max SSE content gap | ≤250 ms | 20 s |

**JOINT-02 class SLO** (40 s windows, 2 req/s, 80 requests/window):

| Class | Traffic share | Requests / 40 s window | TTFT SLO (ms) | E2E SLO (ms) |
| --- | --- | --- | --- | --- |
| image | 40% | 32 | ≤1000 | ≤2500 |
| short_text | 30% | 24 | ≤1000 | ≤3000 |
| long_text | 15% | 12 | ≤4000 | ≤6500 |
| long_output | 15% | 12 | ≤1500 | ≤10000 |

**R6/R7 relative regression gates**:

| R6/R7 gate | Threshold | Scope |
| --- | --- | --- |
| Throughput speedup | ≥1.05× | both waves |
| TTFT P95 ratio | ≤1.10 | both waves |
| TPOT P95 ratio | ≤1.10 | both waves |
| Observed pass | R6 18/20; R7 DP2 RR→COST 5/16 | paired runs |

**Metric distinctions**:

| Concept | Definition |
| --- | --- |
| SLI | measured latency/throughput quantity (TTFT, TPOT, E2E, content gap) |
| Per-request SLO decision | threshold check on one request |
| Offered SLO Attainment | SLO-good / all offered requests, including rejections and timeouts |
| Window Goodput | in-window SLO-good requests / window seconds |
| Cohort Goodput | SLO-good requests / (window + drain) |
| Relative performance gate | paired ratio test across matched runs (R6/R7), not an absolute SLO |

J7 vs J0: 8.06× Window Goodput, 27/160 actively rejected, 83.125% offered SLO; J4: 0 rejected, 85.00% offered SLO, 8.00× Window Goodput. Only 20 s / 40 s test windows; no production 99%/99.9% long-run guarantee is validated. JOINT-02 threshold rationale is not recovered; see [the open-loop report](qwen3vl-single-gpu-inference/docs/latency_open_loop.md).

[Full latency matrices, charts and measurement protocols](docs/latency_benchmark/README.md)

![09C2 latency](docs/latency_benchmark/single_gpu.svg)

![R6 TP2 latency](docs/latency_benchmark/tp2.svg)

![Average input length](docs/latency_benchmark/workload_lengths.svg)

<!-- LATENCY_BENCHMARK_END -->

## Multi-GPU Inference & Communication (MG04 R7)

A second research line on two RTX 3090s in WSL2, without NVLink or usable GPU P2P. It covers
host-staged communication, TP2 rank-local W8, PP2 layer partitions, and DP2 routing. The
module is self-contained under [`multi_gpu/`](multi_gpu/README.md) and keeps the original
single-GPU work intact.

| Observation | Scope |
|---|---|
| TP2 W8 loading 8.49 → 5.96 GiB/rank; logical KV 142,384 → 179,232 | R6 logs (A) |
| TP2 same-G16 pure W8 text: C=8 230.1965 → 302.6170 tok/s; C=16 322.9091 → 393.5454 | R6 raw archive; 18/20 gate |
| R7 DP2 W8 RR G32 text C=64: 509.06 tok/s; TP1 W8 G32: 347.05 | Same R7 protocol; different topology |
| R7 mixed C=32 RR → COST: 239.45 → 266.25 tok/s | 1.112×; workload-dependent |
| R6 archive: 236/236 artifact hashes; 11 PASS / 1 SKIPPED | R6 raw archive verified |
| R7 tasks: 11 PASS / 4 SKIPPED; 20,480 formal requests | R7 aggregate evidence |

![TP2 throughput](multi_gpu/figures/fig_tp2_w8_g16.svg)

The old `104.89 → 302.62` / `181.28 → 393.55` framing mixed an R5 BF16 baseline with an
R6 W8+G16 run; it is no longer the headline. The R6 same-G16 arms isolate the W8 change.
The communication microbenchmark's custom V3 improved its own V1 by 38.35%–46.42%, but
NCCL was faster in all eight same-program configurations. MG02/MG03 source is recovered
but runtime identity is unverified. R7's NCCL ablation did not pass its model-level gate.
The 40K result is synthetic split-layer **inference capacity**, not training Context
Parallel. Read [`multi_gpu/docs/limitations.md`](multi_gpu/docs/limitations.md) before
quoting any number.

## Featured Project: Qwen3-VL Single-GPU Inference Optimization

[English Documentation](qwen3vl-single-gpu-inference/README.md) |
[中文技术文档](qwen3vl-single-gpu-inference/README_CN.md)

Cross-layer inference optimization on a single NVIDIA RTX 3090 (24 GB),
covering CUDA C++, Triton, CUTLASS, selective INT8 quantization,
vLLM runtime integration, CUDA Graphs, and SLO-aware serving.

### End-to-End Performance

| Metric | BF16 Baseline | Dynamic W8 | Improvement |
|---|---:|---:|---:|
| Text throughput, C=1 | 37.074 tok/s | 58.682 tok/s | +58.3% |
| Text throughput, C=8 | 273.533 tok/s | 411.075 tok/s | +50.3% |
| Model-loading memory | 16.65 GiB | 11.59 GiB | -30.4% |
| KV-cache token capacity | 9,600 | 46,400 | 4.83x |

Both configurations use Compile + CUDA Graph.
The optimized serving path is B2 Dynamic Triton W8A16/W8A8.

![Throughput](qwen3vl-single-gpu-inference/assets/figures/throughput_09c2.png)

![Memory and KV Cache](qwen3vl-single-gpu-inference/assets/figures/memory_kv_09c2.png)

### GPU Kernel Engineering

| Independent Microbenchmark | Result |
|---|---:|
| Single-MLP W8A16, M=1 | 2.74x |
| Single-MLP W8A8 candidate, M=192 | 3.51x |
| LM Head INT8 vec4 vs BF16 | 2.159x |
| LM Head INT8 vec4 vs INT8 V2 | 1.403x |
| LM Head global-load instructions | -74.7% |

Kernel engineering includes:

- CUDA W8A16 GEMV and vectorized memory access.
- FP32 accumulators and Warp Shuffle reduction.
- Gate-Up/SwiGLU fusion.
- Triton dynamic W8A8 grouped-tile GEMM.
- CUTLASS INT8 Tensor Core backends.
- Shape-dependent backend dispatch.
- Nsight Compute and Nsight Systems profiling.

These are independent kernel microbenchmarks, not full-model speedups.
The global-load improvement measures instruction count rather than
DRAM traffic volume.

### Inference Runtime and Compiler

- Selective INT8 quantization of 72 MLP projections across 36 layers.
- Single-resident quantized weights and meta-parameter replacement.
- vLLM post-load hooks and dynamic backend dispatch.
- PyTorch Custom Ops and FakeTensor integration.
- CUDA Graph capture/replay and EngineCore execution-path auditing.
- Dynamic M specialization and compilation-cache optimization.
- Strict SwiGLU rounding boundaries and numerical regression testing.

### Serving Performance

| Operating Point | Window Goodput | Offered SLO | Active Rejections |
|---|---:|---:|---:|
| BF16 baseline | 0.20 req/s | 10% | 0/160 |
| W8, zero-rejection configuration | 1.60 req/s | 85% | 0/160 |
| W8, bounded admission configuration | 1.6125 req/s | 83.125% | 27/160 |

The zero-rejection configuration achieves 8.0x window goodput.
The bounded-admission configuration achieves 8.06x window goodput
with an explicit rejection/latency trade-off.

The admission strategies operate at the client entry point and reuse
the native vLLM scheduler.

![Serving Results](qwen3vl-single-gpu-inference/assets/figures/serving_joint02.png)

### Source Code and Technical Documentation

| Component | Source / Documentation |
|---|---|
| CUDA C++ kernels | [kernels/cuda](qwen3vl-single-gpu-inference/kernels/cuda/) |
| CUTLASS backend | [kernels/cutlass](qwen3vl-single-gpu-inference/kernels/cutlass/) |
| LM Head optimization | [kernels/lm_head](qwen3vl-single-gpu-inference/kernels/lm_head/) |
| Triton dynamic quantization | [integration/vllm/dynamic](qwen3vl-single-gpu-inference/integration/vllm/dynamic/) |
| Hybrid runtime integration | [integration/vllm/hybrid](qwen3vl-single-gpu-inference/integration/vllm/hybrid/) |
| Performance benchmarks | [benchmarks](qwen3vl-single-gpu-inference/benchmarks/) |
| Experimental evidence | [results](qwen3vl-single-gpu-inference/results/) |
| Technical reports | [docs](qwen3vl-single-gpu-inference/docs/) |
| Reproduction harness | [repro](qwen3vl-single-gpu-inference/repro/) |
| System architecture | [architecture.md](qwen3vl-single-gpu-inference/docs/architecture.md) |

### Reproducibility Status

| Validation | Status |
|---|---|
| Historical GPU experiments | Available |
| Historical source snapshots | 65 recovered |
| Original evidence references | 130 |
| CPU static audit | PASS |
| Offline unit tests | 9/9 PASS |
| CUDA native compilation | 3/3 PASS |
| Native ABI verification | PASS |
| Independent CUTLASS compilation | NOT_TESTED |
| Independent GPU numerical validation | NOT_TESTED |
| Independent vLLM serving reproduction | NOT_TESTED |
| Full benchmark rerun | NOT_RUN |

Historical measurements and current independent validation are
reported separately.

### License and Usage

The Qwen3-VL subproject is provided for non-commercial learning,
academic research, technical discussion, and portfolio demonstration.

Commercial use of the author's original code and materials requires
prior written authorization.

Third-party components remain subject to their respective licenses.

See the subproject [LICENSE](qwen3vl-single-gpu-inference/LICENSE)
and [NOTICE](qwen3vl-single-gpu-inference/NOTICE).

Copyright (c) 2026 zhuzhule2331.

<!-- QWEN3VL_FEATURED_END -->

---

## Previous LLM Serving Research

The following section preserves the earlier serving performance
experiments and their original documentation.

## LLM Serving Performance Lab

> 中文入口：[README.zh-CN.md](README.zh-CN.md)

A measurement-driven investigation of how **scheduler token budget**, **concurrency**, and
**prefix reuse** interact in vLLM — and of what changes on the GPU when they do.

> **Within the tested regime, the latency–throughput tradeoff of `max_num_batched_tokens`
> depends on concurrency, prefix-cache reuse, and remaining local prefill work.**
> There is no single setting that wins across all of them.

```
Exp08  Behavioral observation          does the MBT effect depend on concurrency?
          │
          ▼
Exp12  Profiler localization           what changes on the GPU?
          │
          ▼
Exp11  Interaction experiment          manipulate remaining local prefill work and re-test
```

### Three numbers

| Experiment | Result |
|---|---|
| **Exp08** — C8, MBT4096 vs 2048 | **TPOT −4.29%**, **throughput +3.64%**, TTFT essentially unchanged |
| **Exp12** — nsys, MBT2048 vs 4096 at C8 | `prepare_prefill` markers **9 → 5**, final prefill marker **≈655.7 ms earlier**; steady-state decode **NOT faster** (34.200 vs 34.412 ms spacing) |
| **Exp11** — MBT4096 vs 512 | throughput advantage **+6.88% → +0.25%** as local compute decreases **≈2020 → 112 tokens/request**; TTFT flips to **+21.62% penalty** |

The chain is `consistent with` / `associated with` / `converging evidence` — **not a proof**.
Exp12 profiled three conditions, not the full factorial, and no scheduler-internal measurement
was taken.

---

### Why this exists

`max_num_batched_tokens` (MBT) is a **static server flag** — changing it requires restarting the
engine. Practitioners still have to pick a value. The usual advice ("bigger is better for
throughput") is a statement about *one* traffic mix.

This repository is the measurement infrastructure and the evidence behind a narrower claim:
that the right MBT is **workload-dependent** within the regime tested here, and that the observed
high-concurrency benefit is **associated with remaining local prefill work** rather than faster
steady-state decode.

### What is in here

| Layer | Location | Contents |
|---|---|---|
| **Experiment code** | `experiments/`, `common/` | the actual runners, clients, validity checks, namespace/prefix machinery, profiler post-processing |
| **Derived analysis** | `results/`, `figures/` | small frozen summary artifacts and the script that plots them |
| **Public documentation** | `README.md`, `docs/` | case study, methodology, reproduction guide, limitations |

These three layers are deliberately kept separate: `results/` holds **frozen aggregates**, not
recomputed ones, and every figure is generated by reading those files (no hand-typed numbers).

### Read next

| If you want… | Go to |
|---|---|
| the narrative | [`docs/case-study.md`](docs/case-study.md) |
| how the measurements were controlled | [`docs/methodology.md`](docs/methodology.md) |
| what each experiment actually ran | [`docs/experiment-map.md`](docs/experiment-map.md) |
| to re-run or re-analyze | [`docs/reproduction-guide.md`](docs/reproduction-guide.md) |
| what this does **not** show | [`docs/limitations.md`](docs/limitations.md) |

---

### Scope and honesty notes

These are load-bearing — please read them before quoting any number above.

- **The workload is text serving.** The model `Qwen3-VL-8B-Instruct` is multimodal, but **no
  images were served** in any experiment here. This is not a multimodal-serving result.
- **Single GPU.** Exp08 and Exp11 formal serving experiments ran on one **RTX 3090** at a
  **220 W** power limit under WSL2. In Exp12, condition C has a contemporaneous **220 W**
  record; conditions A/B have **UNKNOWN** power state. Results do **not** transfer automatically
  to H100/A100 or to multi-GPU serving.
- **Exp12 profiled selected conditions, not the full factorial.** Three conditions
  (C1×MBT2048, C8×MBT2048, C8×MBT4096). The mechanism reading is therefore *converging
  evidence*, not a direct causal proof.
- **Completion length is fixed at 128 tokens**, so `request/s` and `output tok/s` are
  **mathematically coupled** — they are not two independent confirmations.
- **`P0` is the control level: no intended application-level shared prefix.** Its observed cache
  hit ratio is ≈1.2–1.4%, not literally zero. Do not read `P0` as "cache disabled".
- **`P0` throughput vs `PHIGH` (~+104%) is a prefix-cache reuse treatment effect**, not a
  scheduler-tuning result. It should never be quoted as an optimization win.
- **Synchronized bursts, not a real arrival process.** Concurrency here means *N requests
  released together*, not Poisson arrivals.
- **Relative comparisons only.** Absolute latencies are specific to this machine, this vLLM
  build (0.28.0), and this power cap.

### Raw profiler captures

**Raw profiler captures are omitted because of size.** The `.nsys-rep` / `.sqlite` traces are
hundreds of MB and are not useful without the matching GPU. This repository instead contains:

- the profiler **recorded settings** plus a clearly labelled **reconstructed** invocation,
  and the workload definitions (`experiments/exp12_decode_profiling/`),
- the **post-processing script** (`analyze_timeline.py`),
- the **machine-readable timeline summary** and hypothesis status (`results/`),
- the **figures** derived from them.

### Environment

System dependency (not installable via pip): **NVIDIA Nsight Systems ≥ 2024.5**
used here with `CuptiUseRawGpuTimestamps=false` under WSL2.

Python dependencies are in [`requirements.txt`](requirements.txt); configurable paths are in
[`env.example`](env.example). See [`docs/reproduction-guide.md`](docs/reproduction-guide.md).

### Provenance

The code in `common/` and `experiments/` is a **copy** of the frozen scripts that produced the
formal campaign. The originals are unmodified. Every change made during public-repo preparation
— there is exactly one class: absolute host paths replaced by environment variables — is listed
in [`docs/public-code-changelog.md`](docs/public-code-changelog.md). No measurement, scheduling, or
statistical logic was altered.

Evidence boundary: results in `results/` are **aggregates derived from the frozen formal
artifacts**; they are not the raw per-request logs. The raw logs stay private (size + they
contain host paths).

### INT8 LM Head study — V2 baseline and vec4 follow-up

#### Latest: vec4 optimization

The vec4 follow-up is a separately archived experiment on the same fixed LM Head shape
(`[151936, 4096]`, batch≈1, single-token decode, RTX 3090 GPU0).

| Layer | Result | Scope |
|---|---|---|
| Operator | BF16 **2.245 ms** → V2 **1.459 ms** → vec4 **1.040 ms**; BF16→vec4 **2.159×** | LM Head operator only |
| NCU | global-load instructions **−74.7%**; LSU pipe **94.9% → 27.2%**; naïve char4 sectors **3.39× ideal**; final vec4 restores ideal; DRAM **≈882 GB/s** (**96.8%** sustained peak) | single-kernel probe |
| Serving | BF16 **25.5922 ms** → vec4 **24.7129 ms**; client approximate TPOT **−3.44%** | 32-request ABBA, descriptive |

The operator result is **not** a whole-model or serving speedup. The serving result is a
**32-request ABBA descriptive client-side approximate TPOT** observation, with BF16 A1→A2 drift
of ≈3.61%. No significance test was performed and no significant benefit is claimed. See:

- [vec4 module and full narrative](int8-lm-head/vec4/README.md)
- [operator result JSON](int8-lm-head/vec4/operator/final_bench_results.json)
- [NCU key metrics](int8-lm-head/vec4/ncu/ncu_key_metrics.json)
- [32-request serving CSV](int8-lm-head/vec4/serving/results.csv)

#### Historical V2 baseline

The original V2 study lives in [`int8-lm-head/`](int8-lm-head/README.md). It replaces the LM
Head projection with a weight-only INT8 representation plus a hand-written CUDA GEMV, integrates
it into vLLM through a `general_plugins` entry point, and measures the kernel level and the
serving level **separately**.

**V2 boundary, stated up front:** single-GPU (GPU0 only), batch-1 decode, one model, one shape.
Its kernel-level microbenchmark varied across four runs (**1.229×–1.978×**, median of three
repeats **1.303×**); its client-side approximate-TPOT observation is **≈4.14%** with no
significance claim. It is **not** a whole-model speedup, **not** a memory-saving result, and
**not** a lossless-quantization claim.

V2 and vec4 are **different experiments**. Do not compare the V2 96-request result with the vec4
32-request result, add them, or multiply either by the operator ratio. Full methodology, quality
evaluation and limitations are inside `int8-lm-head/`.

### License

No `LICENSE` file is included. This does **not** prevent the repository from being public; it
means default copyright applies and no reuse license is granted. See
[`LICENSE_NOTE.md`](LICENSE_NOTE.md) for the third-party component notes and the author's
license-status record.
