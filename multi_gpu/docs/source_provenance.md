# Source Provenance

The machine-readable map is [`../repro/source_evidence.csv`](../repro/source_evidence.csv).

## Present and public

- `benchmarks/reference/mg04_supervisor.py.txt` — actual R7 supervisor; provenance header
  added only; original SHA256 `e0a8ccd…`.
- `tensor_parallel/overlay/` — actual TP2 W8 overlay, bootstrap and generated Triton kernel
  from the R7 archive.
- `pipeline_parallel/overlay_sitecustomize.py` — actual narrow PP import hook.
- `pipeline_parallel/patch/` — exact one-line upstream patch and `get_pp_indices` tracing
  suffix; full upstream files omitted.
- R7 aggregate CSV/JSON and the small PP trace summary.

## Deliberately omitted

- original MG02/MG03 communication source and CSV (H-grade record only);
- native `.cu/.cpp/.so`/AVX/CUDA source and build outputs;
- the full 117 KiB patched upstream `qwen3_vl.py`;
- raw corpus, request/answer text, token arrays, model weights, checkpoints, Nsight SQLite
  and `.nsys-rep`;
- absolute server paths and GPU UUIDs.

## Rules

A public source file is not proof that it was executed in this release. `ORIGINAL_VERIFIED`
means hash/provenance, not a new GPU run. `PORTED` and `HISTORICAL_RECORD_H` are labeled
separately. Missing native or communication source must not be reconstructed as historical.
