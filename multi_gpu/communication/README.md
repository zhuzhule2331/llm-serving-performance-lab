# Communication

## Status

The final R7 archive did not include the MG02/MG03 source tree. The private release
supplement now supplies recovered source under [`source/`](source/README.md):

- MG02 generator, NCCL pair driver and standalone NCCL microbenchmark;
- MG03 native CUDA worker, PyTorch worker and queue driver;
- launcher payload verification for the three MG03 files.

This is partial recovery. The private MG02 `custom.cu`/`watch.py` baseline and original
run `source_sha256.txt` are absent, so MG02 is
`SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED`. MG03 source and launcher payloads match, but
no GPU log/result is present, so it is `SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED`.
The communication table remains H-grade.

## What was measured

- Two RTX 3090s, WSL2, no usable GPU P2P.
- Host staging: roughly 12.6 GB/s H2D, 10.9 GB/s D2H, 5.7–5.9 GB/s GPU→host→GPU.
- Controlled NCCL SHM Ring/Simple path: four channels, 8 MiB buffer, P2P/IB/cuMem disabled.
- Custom host-mapped AllReduce V1/V2/V3; V3 fused reduce/publish and reduced launch/barrier
  counts.
- Same-program NCCL comparison: NCCL was faster in all eight tested configurations. The
  closest point was 1 MiB × 16, custom 251.05 µs vs NCCL 231.03 µs (8.67% slower).

V3's 38.35%–46.42% P50 reduction is relative to its own V1 implementation, not to NCCL and
not to model end-to-end latency. It is H-grade historical evidence because the raw
controller log/run identity and original record CSV are not in the supplement.

## Public helper

`comm_metrics.py` reads `../data/communication_mg02.csv` and computes V1→V3 reduction and
V1/V3-to-NCCL ratios. It never allocates GPU memory or launches a collective.

```bash
cd multi_gpu
PYTHONPATH=. python - <<'PY'
from communication.comm_metrics import summarize
print(summarize("data/communication_mg02.csv"))
PY
```

## Not claimed

- custom AllReduce beats NCCL;
- a communication microbenchmark improvement is a model speedup;
- MG03 produced an overlap speedup without a recovered GPU log;
- host staging bandwidth is physical PCIe peak;
- NCCL channel count or kernel name proves the exact wire path.
