# Reproducibility Notes

The full reproducibility guide is [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

## CPU checks

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python scripts/make_figures.py
```

The current suite also checks the recovered source manifest, the R6 pure-W8 gate, the
actual R7 router semantics and the TP2 W8 dependency hashes. It regenerates seven SVG
files. These checks cover shape algebra, cost-router behavior, CSV schema, source hashes,
communication ratios and figure presence.

## Historical GPU prerequisites

Two RTX 3090s, WSL2, no P2P, vLLM 0.28.0+cu129, torch 2.13.0+cu129, a local Qwen3-VL-8B
snapshot and the frozen corpus. None of these are downloaded or launched by this repository.

## What cannot be repeated here

The original 223 GB size claim was wrong. The local R7 container is 245,004,235 bytes
(about 234 MiB / 245 MB) and was treated as a source container; only small
source/summary members were selected. The R6 archive was verified privately (236/236
artifact hashes) and its selected aggregate/log evidence is public, but the full R6
archive, model weights, raw corpus, raw Nsight SQLite and the R5 raw archive are not
present. Do not present a CPU audit pass as a historical GPU result.
