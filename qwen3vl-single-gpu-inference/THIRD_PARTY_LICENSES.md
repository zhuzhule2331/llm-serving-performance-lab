# Third-party licenses and notices

This file records the dependencies and provenance boundaries for the public project. It is not legal advice. Exact upstream commits and the
project license is the non-commercial research/portfolio license; exact third-party commits still require pinning.

## Dependencies

| Project | Observed historical version | Official terms | How used here | Obligation |
|---|---|---|---|---|
| vLLM | 0.28.0 observed; exact commit UNKNOWN | Apache-2.0 | Adapters import public APIs; no vLLM source tree vendored | Keep Apache-2.0 terms and notices for adapted files; mark modifications |
| PyTorch | 2.13.0+cu129 observed; exact wheel UNKNOWN | BSD-3-Clause | Runtime/benchmark imports; no PyTorch source vendored | Retain copyright and license notices for any copied portion |
| Triton | 3.7.1 observed; exact wheel UNKNOWN | MIT | Kernel source and JIT calls; no Triton source tree vendored | Retain MIT notice for any copied portion |
| CUTLASS | exact commit UNKNOWN | BSD-3-Clause; `python/CuTeDSL` has a separate NVIDIA EULA | The bridge uses CUTLASS headers/templates; headers are not vendored | Retain BSD-3 terms in source/binary distribution; do not use names for endorsement |
| Qwen3-VL-8B-Instruct | model snapshot observed; not redistributed | Apache-2.0 per model card | Documentation references; no weights/tokenizer distributed | Obtain model separately under its own terms |
| ChartQA | frozen 64-case aggregate only | GPL-3.0 per repository/dataset card; data terms require review | No images, full questions, or full labels distributed; only aggregate and boolean paired outcomes | Do not relicense data; confirm redistribution with the data publisher |
| OmniDocBench | aggregate workload references only | Code Apache-2.0; dataset research-only/non-commercial | No images/documents distributed | Do not redistribute dataset; confirm any aggregate publication |

Official license locations checked on 2026-11-27:

- vLLM: <https://github.com/vllm-project/vllm/blob/main/LICENSE>
- PyTorch: <https://github.com/pytorch/pytorch/blob/main/LICENSE>
- Triton: <https://github.com/triton-lang/triton/blob/main/LICENSE>
- CUTLASS: <https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt>
- Qwen3-VL: <https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct>
- ChartQA: <https://github.com/vis-nlp/ChartQA>
- OmniDocBench: <https://github.com/opendatalab/OmniDocBench>

## What is not vendored

- No vLLM/PyTorch/Triton/CUTLASS source tree.
- No model weights, tokenizer, image, or dataset copy.
- No raw private telemetry or employer data.

Some `integration/` and `benchmarks/` files are historical snapshots that
import or adapt upstream APIs. Inclusion does not relicense those APIs. If an
upstream file was copied or substantially modified, its original copyright
and license must be retained and the modification must be stated.

## Required before public release

1. Pin exact vLLM/PyTorch/Triton/CUTLASS versions or commits.
2. Compare `kernels/cutlass/validated_cutlass_lab.cu` with the chosen CUTLASS
   release/examples and retain the required BSD notice.
3. ChartQA per-case booleans are excluded; confirm aggregate quality-table terms.
4. Have the owner choose the project license; see the private owner decision
   report.
5. Do not present this file as a completed legal review.
