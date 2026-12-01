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

## Historical reference

`reference/mg04_supervisor.py.txt` is the actual R7 supervisor source with only a provenance
header added. It is **not executable by intent**: it needs the server environment, model,
corpus and two GPUs. It is retained so the request-wave, SC/SSE timing, quality, routing,
partition and telemetry logic can be inspected instead of rewritten from memory.

## Frozen data

- `data/r7_saturation_matrix.csv` — actual R7 aggregate matrix (A).
- `data/r7_comparison.csv` — actual R7 comparison table (A).
- `data/r7_quality_matrix.csv`, `data/r7_nccl_abba.csv` — actual aggregate evidence (A).
- `data/r6_tp2_text.csv`, `data/r6_memory_kv.csv` — R5/R6 record values (H; raw R6 archive
  absent locally).
- `data/communication_mg02.csv` — MG02 communication record (H; source absent).

No raw request/answer corpus, Nsight SQLite, model weights or checkpoint is included.
