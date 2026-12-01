# Reproducibility

## What is reproducible here

The CPU-only data and source checks:

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python scripts/make_figures.py        # optional; reads frozen CSVs and writes SVG
```

They verify shape algebra, the cost-router formula, CSV schema, the actual R7 router
semantics, R6 pure-W8 gate arithmetic, recovered-source manifests and the communication
table. The current suite is **17/17 PASS** (Python 3.12). It does **not** prove the
historical GPU results.

## Historical environment

- 2× NVIDIA RTX 3090 24 GiB, sm86;
- WSL2, no usable GPU P2P, NCCL SHM Ring/Simple with four channels and 8 MiB buffer;
- vLLM 0.28.0+cu129, torch 2.13.0+cu129, transformers 5.16.1, Pillow 12.3.0;
- Qwen3-VL-8B-Instruct, BF16 weights, 36 text layers, hidden 4096, intermediate 12288,
  8 KV heads, head_dim 128;
- fixed performance output length 32, temperature 0, ignore_eos true.

Model weights are not distributed. Obtain the model under its upstream license and place it
at a local path; do not commit it.

## Historical entry points

The original R7 supervisor is preserved as
`benchmarks/reference/mg04_supervisor.py.txt`; the R6 supervisor is
`benchmarks/reference/r6_supervisor.py.txt`. Both are **reference-only**: they expect a
server layout, vLLM, two GPUs, a model path, and a frozen corpus that are not included.
Do not run them blindly. The original overlay hooks are under
`tensor_parallel/overlay/` and `pipeline_parallel/`. Recovered communication source is
under `communication/source/`; it is not a portable build.

## Result validation

- `data/r7_saturation_matrix.csv` is the authoritative R7 aggregate table;
- `data/r7_quality_matrix.csv` is the frozen R7 quality summary;
- `data/r6_matrix.csv`, `r6_comparison.csv`, `r6_quality_matrix.csv`,
  `r6_quality_delta.csv` and `r6_pure_w8_gate.csv` are R6 aggregate evidence;
- `data/r6_memory_kv.csv` and `data/r6_runtime_facts.json` are backed by R6 server logs
  (A-grade), including exact line numbers and log SHA256 values;
- `data/communication_mg02.csv` remains H-grade; the recovered source cannot be tied to
  a run identity;
- raw evidence hashes and source provenance are in `repro/source_evidence.csv`.

R6 archive verification: SHA256 `b84dc5e41ffa022a19e13f2410340a4855b2a0d5dad7b0e27e755bb23cae6fef`,
236/236 `artifact_sha256.txt` entries passed. The R5 archive is still absent.

## Compatibility

The public CPU tools use Python 3.10+ and the standard library. The historical overlay code
requires a specific vLLM/PyTorch stack and two GPUs; it is not a portable training or serving
engine. ROCm, single-GPU, different model revisions, and NVLink systems are not validated.
