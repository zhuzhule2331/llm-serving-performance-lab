# Reproducibility

## What is reproducible here

The CPU-only data and source checks:

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python scripts/make_figures.py        # optional; reads frozen CSVs and writes SVG
```

They verify shape algebra, the cost-router formula, CSV schema, and the communication table.
They do **not** prove the historical GPU results.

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
`benchmarks/reference/mg04_supervisor.py.txt`. It is **reference-only**: it expects a server
layout, vLLM, two GPUs, a model path, and a frozen corpus that are not included. Do not run
it blindly. The original overlay hooks are under `tensor_parallel/overlay/` and
`pipeline_parallel/`.

## Result validation

- `data/r7_saturation_matrix.csv` is the authoritative R7 aggregate table;
- `data/r7_quality_matrix.csv` is the frozen quality summary;
- `data/r6_tp2_text.csv` and `data/r6_memory_kv.csv` are H-grade R6 record values;
- raw evidence hashes and source provenance are in `repro/source_evidence.csv`.

## Compatibility

The public CPU tools use Python 3.10+ and the standard library. The historical overlay code
requires a specific vLLM/PyTorch stack and two GPUs; it is not a portable training or serving
engine. ROCm, single-GPU, different model revisions, and NVLink systems are not validated.
