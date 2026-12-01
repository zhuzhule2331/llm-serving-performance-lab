# Source Provenance

The machine-readable map is [`../repro/source_evidence.csv`](../repro/source_evidence.csv).

## Present and public

- `benchmarks/reference/mg04_supervisor.py.txt` — actual R7 supervisor. A three-line
  provenance header was added, and one blank line lost trailing spaces. It is **not**
  byte-identical to the original: original SHA256 `e0a8ccd609284fcba9416ee373c0dcca04c2c1ee11f47283439294bc07c675b8`;
  public SHA256 `bd2ede8b44b26c6b5344e2a03d6956c3925ba36ee79ddf7fc5192bf3fdbbdd92`.
- `benchmarks/reference/r6_supervisor.py.txt` — actual R6 supervisor reference. Header
  added; line endings normalized; one trailing-space line trimmed. Original SHA256
  `b9c66934eefb67e22bb8825169ed1f891fc84e2a0e7c342758f882e0c0bc7528`.
- `tensor_parallel/overlay/` — actual TP2 W8 overlay, bootstrap and generated Triton
  kernel from the R6/R7 archive; overlay bytes are unchanged.
- `pipeline_parallel/overlay_sitecustomize.py` — actual narrow PP import hook.
- `pipeline_parallel/patch/` — exact one-line upstream patch and `get_pp_indices` tracing
  suffix; full upstream files omitted.
- `communication/source/` — recovered MG02 generator/drivers and MG03 worker/queue source.
  MG02: `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED`; MG03:
  `SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED`.
- R7 aggregate CSV/JSON, R6 aggregate CSV, R6 runtime-log evidence and the small PP trace
  summary.

## Evidence upgrade

R6 performance, memory, KV and quality are now backed by the R6 archive rather than by a
transcribed record:

- R6 archive SHA256 `b84dc5e41ffa022a19e13f2410340a4855b2a0d5dad7b0e27e755bb23cae6fef`;
- 236/236 `artifact_sha256.txt` entries verified;
- 11 PASS / 1 SKIPPED in the R6 task ledger;
- raw server logs provide model-loading, KV, Graph and worker markers;
- `r6_quality_matrix.csv` provides the R6 quality values.

R5 remains missing. R6 comparisons that use an R5 baseline are inherited comparisons,
not a new R5 rerun.

## Deliberately omitted

- private MG02 `custom.cu`/`watch.py`, generated binary and run identity;
- MG02 `source_sha256.txt` and controller/GPU log (not found locally);
- MG03 GPU result/log;
- the full 117 KiB patched upstream `qwen3_vl.py`;
- raw corpus, request/answer text, token arrays, model weights, checkpoints, Nsight SQLite
  and `.nsys-rep`;
- absolute server paths and GPU UUIDs.

## Rules

A public source file is not proof that it was executed in this release. `ORIGINAL_VERIFIED`
means hash/provenance, not a new GPU run. `PORTED`, `ORIGINAL_SANITIZED`,
`AGGREGATE_A`, `HISTORICAL_RECORD_H`, `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED`,
`RECOVERED_SOURCE_FRAGMENT_RUNTIME_UNVERIFIED` and
`SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED` are labeled separately. Do not promote a
recovered source file to a runtime claim without a matching run identity.
