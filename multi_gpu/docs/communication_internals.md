# Communication Internals

> **Source status:** the original MG02/MG03 communication source is not in the final R7 archive.
> This document is an H-grade engineering summary from the project record; no original
> communication kernel is included or claimed as public source.

## 1. Hardware constraint

Two RTX 3090s, no usable P2P, WSL2, and host-mediated transport. Historical host-staging
measurements were roughly 12.6 GB/s H2D, 10.9 GB/s D2H, and 5.7–5.9 GB/s GPU→host→GPU.
These are serial host-staging bandwidths, not NCCL SHM or physical PCIe peaks.

## 2. NCCL controlled path

The historical configuration disabled P2P, IB and cuMem, kept SHM enabled, and used a
controlled Ring/Simple path with four channels and an 8 MiB buffer. It is a controlled
comparison, not a claim that these are production-optimal NCCL settings. A configured
channel count does not prove every message used that many active channels; a kernel name
containing `RING_LL` does not prove the actual low-latency protocol.

## 3. Custom host-mapped AllReduce

The research prototype used mapped host memory for the data plane and a CPU socket for
control. It is **not** P2P, RDMA, GPUDirect, or a CUDA IPC device-handle path.

| Version | Layout | Kernel launches / stream waits / barriers per batch |
|---|---|---:|
| V1 | one 1 MiB slot per rank | 2N / 2N / 2N |
| V2 | two alternating banks | 2N / 2N / N+1 |
| V3 | V2 + Reduce writes the next bank | N+1 / N+1 / N+1 |

V3 reduced the custom V1 P50 by **38.35%–46.42%** in the formal ENDURANCE_V2 microbenchmark
(8 KiB–1 MiB, 16-step dependent communication). This is a communication microbenchmark, not
an end-to-end model speedup.

## 4. NCCL comparison

The same-program NCCL_PAIR test reported lower P50 than the custom path for all tested
configurations. The closest point was 1 MiB × 16: custom **251.05 µs** versus NCCL
**231.03 µs**, about **8.67%** slower. The project therefore does **not** claim that the
custom AllReduce beats NCCL.

## 5. CUDA Graph

The historical graph experiments reduced launch/submission gaps for repeated collectives,
especially at 8 KiB × 16, but a graph launch gap is not the same as end-to-end model
latency. R7 NCCL ablations did not produce a positive model-level gate. See
`cuda_graph_optimization.md` and `performance_analysis.md`.

## 6. What is missing

- original MG02/MG03 source and native binaries;
- a portable host-mapped AllReduce build;
- production multi-node or RDMA evidence;
- a claim that the microbenchmark gain transfers to Qwen3-VL serving.
