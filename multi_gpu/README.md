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

## Results at a glance

| Area | Verified result | Scope |
|---|---|---|
| TP2 W8 quantization | model loading **8.49 → 5.96 GiB per rank** | R6 record; H grade |
| TP2 KV capacity | **142,384 → 179,232 logical tokens** | R6 record; capacity, not concurrency |
| TP2 W8 + G16 | text C=8 **104.89 → 302.62 tok/s**; C=16 **181.28 → 393.55 tok/s** | R6 record; includes Graph-capture expansion |
| R7 DP saturation | DP2 W8 RR G32 text C=64 **509.06 tok/s**; TP1 W8 G32 **347.05 tok/s** | R7 matrix; not a cross-protocol speedup claim |
| R7 dynamic routing | mixed C=32 RR **239.45** → COST **266.25 tok/s** | R7 matrix; 1.112×, gate not universally passed |
| R7 NCCL ablation | 20/20 geometric means below 1; median 0.9597 | R7 matrix; keep default NCCL |
| R7 coverage | 15 tasks: **11 PASS, 4 SKIPPED**; 20,480 formal requests | R7 evidence |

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
communication/       host staging, NCCL SHM, custom AllReduce record
tensor_parallel/     TP2 shapes, local W8 overlay, scale caveats
pipeline_parallel/   upstream patch, layer partition, timeline boundaries
data_parallel/       RR and in-flight-cost routing reference
benchmarks/          frozen CSV aggregation and the sanitized supervisor reference
data/                small aggregate tables and provenance
figures/             SVG charts generated from the frozen tables
docs/                architecture, methodology, analysis, limitations
repro/               source-to-evidence map and CPU checks
tests/               CPU-only unit tests
```

## CPU-only quick start

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python - <<'PY'
from tensor_parallel.shapes import tp2_shapes, scale_equivalence_note
print(tp2_shapes())
print(scale_equivalence_note())
PY
```

No command here starts vLLM, loads weights, or accesses a GPU. Source files under
`benchmarks/reference/` and `tensor_parallel/overlay/` are historical references; they are
not installed or executed by the tests.

## Source and evidence boundary

- **ORIGINAL_VERIFIED:** R7 `mg04_supervisor.py`, TP W8 overlay package and generated Triton
  kernels; hashes recorded in `repro/source_evidence.csv`.
- **PORTED / REDACTED:** public PP patch text and path-free overlay hooks. The full 117 KiB
  patched upstream model file is deliberately not copied.
- **MISSING:** original MG02/MG03 communication source and native `.cu/.cpp/.so`; the
  communication record is H-grade historical evidence.
- **NOT COMPLETED:** real 32K/40K corpus training, PP microbatch scheduling, TP2 G32
  saturation (telemetry lost), and global-scale TP W8.

No model weights, raw corpus, checkpoint, Nsight SQLite, or private request log is included.
See [`docs/limitations.md`](docs/limitations.md), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and the root
[`README.md`](../README.md) for the complete release boundary.
