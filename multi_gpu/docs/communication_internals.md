# Communication Internals

> **Source status:** the private supplement recovered the MG02 generator/drivers and the
> MG03 native/PyTorch workers. It does **not** contain the private MG02 `custom.cu`/
> `watch.py` baseline, an MG02 run `source_sha256.txt`, or any MG03 GPU result log. The
> communication table remains H-grade; source content is now public, but runtime identity
> is not proven. See `communication/source/README.md`.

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

The recovered MG02 generator embeds this exact environment and an NCCL pair branch. The
recovered MG03 PyTorch worker uses the same controlled environment for its NCCL reference.

## 3. MG02 custom host-mapped AllReduce

The research prototype used mapped host memory for the data plane and a CPU socket for
control. It is **not** P2P, RDMA, GPUDirect, or a CUDA IPC device-handle path.

The recovered generator contains the real candidate paths:

- `add_pair` / `reduce_vec<2>` and `reduce_vec<8>`: packed BF16 addition in 32-bit and
  128-bit groups, with a scalar tail;
- `fused_reduce_publish`: reduces the peer value and writes the result to the next bank,
  fusing the reduce and publish stage;
- a double-bank layout with the next bank selected by `2*bank+rank`;
- a copy-engine publish option (`ce`) in addition to the kernel publish;
- correctness checks, input and result mismatch checks, guard bytes, and paired
  scalar/vector timing;
- controlled NCCL pair code with `NCCL_ALGO=Ring`, `NCCL_PROTO=Simple`, four channels,
  8 MiB buffer, P2P/IB/cuMem disabled.

The fragment file `communication/source/mg02_recovered_kernel_fragments.cu.fragment`
shows these exact excerpts. The generator depends on the absent private
`custom.cu`/`watch.py`, so the fragment is not a complete build.

The historical V1/V2/V3 accounting is:

| Version | Layout | Kernel launches / stream waits / barriers per batch |
|---|---|---:|
| V1 | one 1 MiB slot per rank | 2N / 2N / 2N |
| V2 | two alternating banks | 2N / 2N / N+1 |
| V3 | V2 + Reduce writes the next bank | N+1 / N+1 / N+1 |

V3 reduced the custom V1 P50 by **38.35%–46.42%** in the formal ENDURANCE_V2
microbenchmark (8 KiB–1 MiB, 16-step dependent communication). This is a communication
microbenchmark, not an end-to-end model speedup. The table remains H-grade because the
source cannot be tied to the original run identity.

## 4. MG03 native overlap experiment

`communication/source/mg03_pipeline_worker.cu` is the recovered native worker. It uses:

- two non-blocking CUDA streams, `pub` and `red`;
- a rank-symmetric host-mapped buffer, registered with `cudaHostRegisterMapped` and
  addressed through `cudaHostGetDevicePointer`;
- one region per rank, with `0xa5` guard bytes around each payload;
- a socket sequence barrier between publish and reduce;
- modes: whole transfer, serial chunks, and overlap chunks where all chunk reduces are
  enqueued before a single final sync.

The layout is a **two-bank, rank-symmetric host-mapped layout**, not a temporal
ping-pong of the next data bank. No P2P is available, so the peer does not read device
memory directly; it reads the published host-mapped region.

`communication/source/mg03_pipeline_torch.py` is the PyTorch/NCCL reference:

- `comp` and `comm` CUDA streams;
- per-chunk `ready` and `done` events;
- serial-chunk mode waits on the previous `done` event before the next compute chunk;
- overlap mode does not insert that previous-chunk wait; each chunk's NCCL all-reduce is
  still an async operation joined at the end;
- reference checks use `torch.equal` for the linear case and `assert_close` for MLP;
- the NCCL library hash and loaded library path are checked.

The launcher embeds gzip/base64 copies of the queue, native worker and torch worker.
`communication/source/mg03_launcher_manifest.json` records that all three payloads are
byte-equal to the recovered source files.

**There is no GPU log or result archive for MG03 in the supplement.** The implementation
is recovered; the overlap gain, correctness under load, and latency are not independently
verified. Do not quote a speedup.

## 5. NCCL comparison

The same-program NCCL_PAIR test reported lower P50 than the custom path for all tested
configurations. The closest point was 1 MiB × 16: custom **251.05 µs** versus NCCL
**231.03 µs**, about **8.67%** slower. The project therefore does **not** claim that the
custom AllReduce beats NCCL.

## 6. CUDA Graph

The historical graph experiments reduced launch/submission gaps for repeated collectives,
especially at 8 KiB × 16, but a graph launch gap is not the same as end-to-end model
latency. R7 NCCL ablations did not produce a positive model-level gate. See
`cuda_graph_optimization.md` and `performance_analysis.md`.

## 7. What remains missing

- private MG02 `custom.cu`/`watch.py` baseline and generated binary;
- original MG02 `source_sha256.txt` and controller/GPU log;
- MG03 GPU result/log and original run identity;
- portable host-mapped AllReduce build;
- production multi-node or RDMA evidence;
- any claim that a microbenchmark gain transfers to Qwen3-VL serving.
