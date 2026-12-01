# Multi-GPU Architecture

## Topologies are not interchangeable

```mermaid
flowchart TB
  subgraph TP2["TP2: tensor parallel"]
    T0[Rank 0<br/>Gate/Up [12288,4096]<br/>Down [4096,6144]] --> AR[outer row-parallel AllReduce]
    T1[Rank 1<br/>Gate/Up [12288,4096]<br/>Down [4096,6144]] --> AR
  end
  subgraph PP2["PP2: split layers"]
    P0[Worker 0<br/>layers 0..15 or 0..19] -->|activation| P1[Worker 1<br/>layers 16..35 or 20..35]
  end
  subgraph DP2["DP2: independent replicas"]
    R0[Replica 0<br/>full model]
    R1[Replica 1<br/>full model]
    C[client router] --> R0
    C --> R1
  end
```

- **TP2** shards each MLP projection; the request traverses both ranks and the output is
  reduced by the row-parallel collective.
- **PP2** assigns whole transformer layers to workers; activation tensors cross the stage
  boundary.
- **DP2** runs two full replicas; each request is routed to one replica, and KV cache is not
  shared across replicas.

The 40K capacity experiment in the companion record is **split-layer inference**, not
training Context Parallel. Do not describe it as Tensor Parallel or PP microbatch training.

## Data path for TP2 W8

```mermaid
flowchart LR
  X[BF16 activation X[M,K]] --> Q[rank-local per-token INT8 activation]
  W[rank-local INT8 weight + FP32 output scale] --> MM[W8A8 GEMM / W8A16 GEMV]
  Q --> MM
  MM --> I[INT32 accumulation]
  I --> D[FP32 dequant / BF16 output]
  D --> AR[row-parallel AllReduce]
```

For M=1, the historical overlay dispatches a W8A16 GEMV path; for M>1 it dynamically
quantizes activations and runs W8A8. M is the token-row count of the current linear
operation, not a synonym for decode or prefill.

## Source completeness

The R7 archive contains the supervisor and TP/PP overlays. Original MG02/MG03 communication
source and native CUDA/C++ kernels are missing. The public module documents those mechanisms
without inventing missing source. See `repro/source_evidence.csv` and
`docs/failure_analysis.md`.
