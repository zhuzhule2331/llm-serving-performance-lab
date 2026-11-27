# Dependency versions

## Historical experiment environment (observed)

| Item | Value | Status |
|---|---|---|
| Python | 3.12.14 | observed in archive |
| PyTorch | 2.13.0+cu129 | observed in archive |
| Triton | 3.7.1 | observed in archive |
| vLLM | 0.28.0 | observed in archive; exact commit/fork UNKNOWN |
| CUDA toolkit (LM Head probe) | 12.6 | observed |
| CUDA runtime (torch) | 12.9 | observed |
| CUTLASS | UNKNOWN | headers not recovered; no pinned commit |
| GPU | RTX 3090, sm_86, 24 GB | observed |
| Qwen3-VL snapshot | observed path hash, weights not distributed | obtain separately |

Historical results are tied to this environment. Do not silently replace it
with the latest packages and claim a reproduction.

## Current local verification environment

| Item | Value |
|---|---|
| Python | 3.12.14 |
| CMake | 3.16.3 |
| nvcc | 12.9.86 |
| PyTorch/Triton/vLLM | not installed |
| GPU | not available in this workspace |
| Native build | `w8_backend`, `w8_v7`, `w8_v6c` host compile PASS |
| CUTLASS build | NOT_TESTED |
| CUDA correctness | NOT_TESTED |
| vLLM serving | NOT_TESTED |

## Recommended reproduction environment

A compatible environment must be pinned by the owner from the historical
server or a lawful upstream release. Do not use latest-by-default. The
`requirements/gpu.observed.txt` file is an observation record, not a tested
lock file.

## Data and model acquisition

- Qwen3-VL: obtain the official model snapshot from the publisher under its
  terms; do not commit weights.
- ChartQA: obtain from its official dataset source; do not commit images or
  full questions. See `THIRD_PARTY_LICENSES.md`.
- OmniDocBench: obtain from its official source; no images/documents are in
  this repository.
