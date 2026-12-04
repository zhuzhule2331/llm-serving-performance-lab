# Qwen3-VL-8B Multi-GPU Inference & Communication

This module extends the single-GPU Qwen3-VL study with the MG04/R5–R7 research on two
RTX 3090s in WSL2, without NVLink and without usable GPU P2P. It is an **evidence-first
engineering record**: source snapshots, aggregate result tables, reproducibility notes,
and explicit negative results. It does not launch a model, allocate a GPU, or claim that the
historical server runs are reproducible on this machine.

The single-GPU project remains under
[`../qwen3vl-single-gpu-inference/`](../qwen3vl-single-gpu-inference/README.md). The two
projects share a model and an optimization vocabulary, but their performance protocols are
not interchangeable.

<!-- LATENCY_BENCHMARK_BEGIN -->

## Latency and throughput

| Workload / concurrency | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms/tok) | TPOT P95 (ms/tok) | E2E P50 (ms) | E2E P95 (ms) | Output tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text C8 | 424.35 → 373.83 | 507.28 → 422.83 | 22.30 → 14.47 | 31.63 → 23.41 | 1117.85 → 829.92 | 1147.88 → 877.11 | 230.20 → 302.62 |
| sat_mixed C32 | 922.38 → 1272.73 | 2989.82 → 2439.89 | 57.54 → 63.42 | 199.42 → 112.48 | 3068.38 → 3398.06 | 7820.36 → 4823.99 | 239.45 → 266.25 |

First row: R6 TP2 BF16 → W8. Second: R7 DP2 RR → COST; different protocols. The second row improves tails while medians increase. Workload lengths: R6 text 190.03, long 1221.81, image 474.53, mixed 598.66; R7 saturation text 328.98, long 1249.73, image 485.96, mixed 590.93; all 32 output tokens per request. Execution totals repeat frozen workload pools; see the workload table. The saturation matrix mixes G16 and G32 graph-capture configurations; R7 admission bins are selection ranges, not sample min/max.

[Full TP/DP/PP latency evidence](docs/latency_benchmark.md)

<!-- LATENCY_BENCHMARK_END -->

## Results at a glance

| Area | Verified result | Scope |
|---|---|---|
| TP2 W8 quantization | model loading **8.49 → 5.96 GiB per rank** | R6 logs; A grade |
| TP2 KV capacity | **142,384 → 179,232 logical tokens** | R6 logs; capacity, not concurrency |
| TP2 pure W8 at G16 | text C=8 **230.1965 → 302.6170 tok/s**; C=16 **322.9091 → 393.5454 tok/s** | R6 same-G16 ablation; 18/20 gate |
| R7 DP saturation | DP2 W8 RR G32 text C=64 **509.06 tok/s**; TP1 W8 G32 **347.05 tok/s** | R7 matrix; not a cross-protocol speedup claim |
| R7 dynamic routing | mixed C=32 RR **239.45** → COST **266.25 tok/s** | R7 matrix; 1.112×, gate not universally passed |
| R7 NCCL ablation | 20/20 geometric means below 1; median 0.9597 | R7 matrix; keep default NCCL |
| R7 coverage | 15 tasks: **11 PASS, 4 SKIPPED**; 20,480 formal requests | R7 evidence |
| R6 archive | **236/236** artifact hashes; 11 PASS / 1 SKIPPED | R6 raw archive |

The 509.06 vs 347.05 comparison uses the same R7 saturation protocol but different topology
and replica counts. It is a descriptive efficiency observation, not a claim that DP is a
universal 1.47× improvement.


![TP2 throughput](figures/fig_tp2_w8_g16.svg)

![DP saturation](figures/fig_dp_saturation.svg)

![Memory and KV](figures/fig_memory_kv.svg)

![Communication](figures/fig_communication.svg)

![PP stage](figures/fig_pp_stage.svg)

![TP data flow](figures/fig_tp_dataflow.svg)

![PP partition](figures/fig_pp_partition.svg)


## Deep dive

- [Architecture](docs/architecture.md)
- [Communication internals](docs/communication_internals.md)
- [TP2 W8 quantization](docs/tp_w8_quantization.md)
- [CUDA Graph optimization](docs/cuda_graph_optimization.md)
- [Pipeline parallelism](docs/pipeline_parallelism.md)
- [DP serving scheduler](docs/dp_serving_scheduler.md)
- [Benchmark methodology](docs/benchmark_methodology.md)
- [Performance analysis](docs/performance_analysis.md)
- [Failure analysis](docs/failure_analysis.md)
- [Source provenance](docs/source_provenance.md)
- [R6 runtime evidence](docs/evidence/r6_runtime_evidence.md)
- [TP2 W8 dependencies](tensor_parallel/DEPENDENCIES.md)
- [Communication source provenance](communication/source/README.md)
- [Limitations](docs/limitations.md)

## Why this is difficult

The two GPUs have no usable direct peer path. A collective therefore travels through host
memory and NCCL's shared-memory path. The project separates four questions:

1. **Communication:** host staging, NCCL SHM, graph launch gaps, and a host-mapped
   AllReduce prototype.
2. **Tensor parallel:** column/row-parallel MLP partitions, rank-local W8 scales, and the
   outer AllReduce.
3. **Pipeline parallel:** layer partitions and the upstream architecture-config patch.
4. **Data parallel:** two independent vLLM replicas, round-robin versus in-flight cost
   routing, and saturation behavior.

These are different topologies. Split-layer PP inference is not training Context Parallel;
DP replicas do not share KV cache; TP2 is not a single GPU with twice the memory.

## Layout

```text
communication/       host staging, NCCL SHM, recovered MG02/MG03 source
tensor_parallel/     TP2 shapes, local W8 overlay, dependency preflight
pipeline_parallel/   upstream patch, layer partition, timeline boundaries
data_parallel/       RR, in-flight-cost routing, actual R7 excerpt
benchmarks/          frozen CSV aggregation and R6/R7 supervisor references
data/                small aggregate tables, R6 evidence, provenance
figures/             SVG charts generated from the frozen tables
docs/                architecture, methodology, R6 evidence, limitations
repro/               source-to-evidence map and CPU checks
tests/               CPU-only unit tests
```

## CPU-only quick start

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python tensor_parallel/check_env.py --json   # expected FAIL without the serve environment
PYTHONPATH=. python - <<'PY'
from tensor_parallel.shapes import tp2_shapes, scale_equivalence_note
print(tp2_shapes())
print(scale_equivalence_note())
PY
```

No command here starts vLLM, loads weights, or accesses a GPU. Source files under
`benchmarks/reference/` and `tensor_parallel/overlay/` are historical references; they are
not installed or executed by the tests. `check_env.py` is a new CPU-only configuration
audit, not a GPU test.

## Source and evidence boundary

- **ORIGINAL_VERIFIED:** R7/R6 supervisor references, TP W8 overlay package, generated
  Triton kernel, MG03 worker/torch source; hashes in `repro/source_evidence.csv`.
- **ORIGINAL_SANITIZED:** R6 supervisor and MG02/MG03 driver copies with path/header edits.
- **PORTED / REDACTED:** public PP patch text, path-free overlay hooks and cleaned R7
  router. The full 117 KiB patched upstream model file is deliberately not copied.
- **SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED:** MG02 generator/drivers. The private
  `custom.cu`/`watch.py` and original run hash are absent.
- **SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED:** MG03 source; launcher payloads match,
  but no GPU log/result is present.
- **A:** R6 aggregate and runtime log evidence verified against the R6 archive; R7
  aggregate evidence.
- **H:** R5 records and inherited R5 baselines; MG02 communication table.
- **NOT COMPLETED:** real 32K/40K corpus training, PP microbatch scheduling, TP2 G32
  saturation (telemetry lost), and global-scale TP W8.

The local R7 container is **245,004,235 bytes**, not a 223 GB archive. No model weights,
raw corpus, checkpoint, Nsight SQLite, or private request log is included. See
[`docs/limitations.md`](docs/limitations.md),
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and the root
[`README.md`](../README.md) for the complete release boundary.
