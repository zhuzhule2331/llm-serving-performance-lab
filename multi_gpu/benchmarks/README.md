# Benchmarks

## Runnable CPU code

`aggregate.py` validates and summarizes the frozen R7 aggregate matrix. It does not contact
a server or load a model.

```bash
cd multi_gpu
PYTHONPATH=. python - <<'PY'
from benchmarks.aggregate import load_matrix, summarize
print(summarize(load_matrix("data/r7_saturation_matrix.csv")))
PY
```

## Historical references

`reference/mg04_supervisor.py.txt` is the actual R7 supervisor source with a provenance
header and one whitespace-only change. `reference/r6_supervisor.py.txt` is the R6
reference with a header and line-ending/whitespace normalization. Both are **not
executable by intent**: they need the server environment, model, corpus and two GPUs.
They are retained so the request-wave, timing, quality, routing, partition and telemetry
logic can be inspected instead of rewritten from memory.

## Frozen data

- `data/r7_saturation_matrix.csv` — actual R7 aggregate matrix (A).
- `data/r7_comparison.csv` — actual R7 comparison table (A).
- `data/r7_quality_matrix.csv`, `data/r7_nccl_abba.csv` — actual aggregate evidence (A).
- `data/r6_matrix.csv`, `data/r6_comparison.csv`, `data/r6_quality_matrix.csv`,
  `data/r6_quality_delta.csv`, `data/r6_tasks.csv` — R6 aggregate evidence (A), backed by
  236/236 artifact hashes.
- `data/r6_tp2_text.csv`, `data/r6_memory_kv.csv`, `data/r6_pure_w8_gate.csv` — R6
  derived/A-grade tables; exact pure-W8 gate is 18/20.
- `data/r6_runtime_facts.json` — R6 archive/log facts with source line numbers and log
  SHA256 values.
- `data/communication_mg02.csv` — MG02 communication record (H; source recovered but run
  identity unverified).

No raw request/answer corpus, Nsight SQLite, model weights or checkpoint is included.
