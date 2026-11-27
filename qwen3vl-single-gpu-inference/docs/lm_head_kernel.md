# LM Head INT8 probe (separate legacy experiment)

The private full archive contains an independent LM Head investigation. It is
included here because the source and raw results are sufficient for a scoped
kernel note, but it is **not** merged into the main MLP result or the v8.0
resume table.

## Shape and baseline

`lm_head.weight` for Qwen3-VL-8B-Instruct is `[151936, 4096]` BF16. The
baseline V2 kernel is a weight-only INT8 GEMV:

- 4 warps per block;
- 1 warp per output row;
- FP32 activation vector;
- INT8 weights with FP32 per-output-row scales;
- FP32 output.

Source: [`kernels/lm_head/baseline_int8_gemv_v2.cu`](../kernels/lm_head/baseline_int8_gemv_v2.cu).

## Probes

The probe source
[`kernels/lm_head/ncu_int8_probe.cu`](../kernels/lm_head/ncu_int8_probe.cu)
contains three variants:

1. `int8_gemv_v2`: exact baseline snapshot.
2. `int8_gemv_char4_probe`: vectorize only the INT8 weight load with `char4`.
   This reduced global-load instructions, but made scalar activation reads
   stride across lanes and inflated L1/L2 sectors.
3. `int8_gemv_char4_float4_probe`: vectorize both weight and activation with
   `char4` + `float4`. This keeps both warp access patterns contiguous.

The binding is
[`kernels/lm_head/ncu_int8_probe.cpp`](../kernels/lm_head/ncu_int8_probe.cpp).
The benchmark is
[`benchmarks/lm_head/final_bench.py`](../benchmarks/lm_head/final_bench.py);
it requires the exported INT8 artifact and an optional BF16 shard, both
external to this repository.

## Measured result

Same-process final benchmark (`final_v4`):

- 12 rounds, 64 measured iterations per case;
- 256 V2 heater iterations before each measured group;
- synthetic BF16-rounded activation (unless the optional captured hidden
  vector is supplied);
- BF16 `torch.mm` with preallocated output, compared in the same process;
- clock logs captured after every group.

| Case | Median |
|---|---:|
| BF16 | 2.244608 ms |
| INT8 V2 | 1.459128 ms |
| INT8 vec4 | 1.039640 ms |

Ratios:

```text
BF16 / V2   = 1.538×
BF16 / vec4 = 2.159×
V2 / vec4   = 1.403×
```

`BF16/vec4` includes both a precision change and the vectorized INT8
implementation. `V2/vec4` compares two INT8 GEMV implementations and is the
more direct measure of the backend change. Both are **single-kernel** LM Head
results. They do not include the rest of the model, sampling, scheduling, or
serving. The 2.159× number must not be presented as end-to-end or as a
full-model MLP result.

Correctness across 8 sampled activation vectors:

```text
max_abs        = 4.470348358154297e-08
max_relative_l2 = 9.490062780059816e-08
top1_all       = true
```

## NCU instruction evidence

The NCU follow-up recorded the following for the same 151936×4096 shape:

| Variant | Global-load instructions | Duration | DRAM read throughput |
|---|---:|---:|---:|
| V2 | 39,047,552 | 748.736 µs | 832.601 GB/s |
| char4-only | 24,461,696 | 742.560 µs | 838.965 GB/s |
| vec4 | 9,875,840 | 706.368 µs | 882.340 GB/s |

`1 − 9,875,840 / 39,047,552 = 74.708%`, which is the source of the **−74.7%
global-load instruction count** statement. It is an instruction-count metric,
not a 74.7% reduction in DRAM bytes: all three variants read roughly 623 MB
of weights. The char4-only probe also showed inflated L1/L2 sectors
(theoretical sectors 330,916,608 vs 97,542,912 ideal), which is why it was
not selected.

The NCU and final benchmark are different measurement contexts. The final
benchmark's clock log is the appropriate source for the 2.159× latency ratio;
the NCU table is the source for the instruction count and bandwidth
explanation. They are not multiplied together.

## Historical quality check

A separate small task set compared BF16 and INT8 LM Head outputs. The
archived objective summary shows agreement on most items, with one
“advanced reasoning” item unparsed/incorrect for INT8 in a 4-item category.
That is a screening observation, not a non-inferiority result. The full
question/answer corpus is not included in this repository.

## Why it is separate

The LM Head is outside the measured B2/B4/B5 MLP optimization boundary. The
main 09C2 metrics compare B1 BF16 Graph vs B2 Dynamic W8 MLP Graph; they do
not include the LM Head probe. Keeping the experiments separate prevents a
reader from adding 2.159× to 58.3% or assuming the LM Head is part of the
serving backend.

## Figure

![LM Head single-kernel probe](../assets/figures/lm_head_probe.png)

## Files and evidence

- Source: [`kernels/lm_head/`](../kernels/lm_head/)
- Sanitized result summary: [`results/lm_head/final_bench_results.summary.json`](../results/lm_head/final_bench_results.summary.json)
- NCU metrics: [`results/lm_head/ncu_key_metrics.json`](../results/lm_head/ncu_key_metrics.json)
- Scope notes: [`results/lm_head/README.md`](../results/lm_head/README.md)
- Build/run: [`benchmarks/lm_head/`](../benchmarks/lm_head/)

## Limits

- Synthetic activation, not a full serving trace.
- Single LM Head GEMV, not full model.
- The BF16 comparison uses `torch.mm` in the same process; it is not a
  vendor-library end-to-end baseline.
- No local GPU rerun in this review environment.
- The exact artifact and model shard are not distributed; reproduce only with
  assets you are authorized to use.
