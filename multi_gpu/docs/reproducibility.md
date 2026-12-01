# Reproducibility Notes

The full reproducibility guide is [`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md).

## CPU checks

```bash
cd multi_gpu
PYTHONPATH=. python -m unittest discover -s tests -v
python scripts/make_figures.py
```

Expected: 9 tests pass and seven SVG files are regenerated. These checks cover shape algebra,
cost-router behavior, CSV schema, source hashes, communication ratios and figure presence.

## Historical GPU prerequisites

Two RTX 3090s, WSL2, no P2P, vLLM 0.28.0+cu129, torch 2.13.0+cu129, a local Qwen3-VL-8B
snapshot and the frozen corpus. None of these are downloaded or launched by this repository.

## What cannot be repeated here

The original 223 GB research archive was not copied or unpacked. The 245 MB local R7 archive
was treated as a source container; only small source/summary members were selected. The full
model weights, corpus, raw Nsight SQLite and R5/R6 archive are not present. Do not present a
CPU audit pass as a historical GPU result.
