# Third-party notices and license boundary

This repository-level research addition does **not** add a new project-wide license. The
existing repository has no root `LICENSE`; see `../LICENSE_NOTE.md`. The author's original
code remains under default copyright unless the owner later chooses otherwise. Do not
relicense third-party components.

## Upstream patch

The PP2 initialization fix follows vLLM PR **#43272** and changes one call in
`vllm/model_executor/models/qwen3_vl.py`. Only a minimal patch is included; the full
upstream file is not copied. vLLM is Apache-2.0. Preserve upstream copyright and license
notices if this patch is reused.

## Runtime dependencies

| Component | Role | Terms |
|---|---|---|
| vLLM 0.28.0+cu129 | serving engine | Apache-2.0 (historical exact commit/wheel not recovered) |
| PyTorch 2.13.0+cu129 | tensor/runtime and extension | BSD-style |
| Triton 3.7.1 | generated W8A8 kernel runtime | MIT |
| Transformers 5.16.1 | model loading/tokenizer | Apache-2.0 |
| Qwen3-VL-8B-Instruct | model under test | upstream model card; weights are not distributed |
| NVIDIA CUDA/Nsight | toolchain/profiler | NVIDIA terms; no captures redistributed |

## Data and results

R6/R7 aggregate CSV/JSON and R6 runtime facts are author-produced measurement evidence.
No raw corpus, request text, token arrays, model weights, checkpoint, Nsight SQLite or
`.nsys-rep` is included. The communication table is a transcribed H-grade record. MG02
source is recovered but depends on an absent private `custom.cu`/`watch.py`; MG03 source
and launcher payloads match, but no GPU result is recovered. Do not present either as a
portable upstream component.
