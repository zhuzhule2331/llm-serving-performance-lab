# Reproducibility and local verification

## What is verified here

The local verification was run on 2026-11-27 in a CPU-only WSL2
workspace:

| Check | Command | Result |
|---|---|---|
| Python | `python3.12 --version` | 3.12.14 |
| CUDA compiler | `nvcc --version` | 12.9.86 |
| CMake | `cmake --version` | 3.16.3 |
| CPU audit | `python3.12 -B tests/audit_release.py` | PASS on 185 public-candidate files |
| Offline unit tests | `python3.12 -B -m unittest discover -s repro/tests -v` | 9/9 PASS |
| Dry-run build plan | `python3.12 -B -m repro build --target v7 --dry-run` | PASS |
| Native host compile | `bash scripts/build/build_native.sh` | PASS for `w8_backend`, `w8_v7`, `w8_v6c` |
| ABI symbol check | `repro.build.check_symbols` | PASS |
| CUTLASS compile | `-DQWEN3VL_BUILD_CUTLASS=ON` | NOT_TESTED: no local pinned headers |
| CUDA device execution | — | NOT_TESTED |
| vLLM service | — | NOT_TESTED |
| Independent full benchmark | — | NOT_RUN |

The native build created (ignored by Git):

```text
build/cmake/libw8_backend.so  sha256 b668fec23d569b4d3beca19cb3395015a316aebdad2ab64e79a13aee7fb74709
build/cmake/libw8_v7.so       sha256 8f10db18703e4e697d51c41c31e320ca91507a5cdc9ab941b1b8c053fba04965
build/cmake/libw8_v6c.so      sha256 c720d0dccc80f636cfcdc5071c7c3b78d0e4c78e1fb4278b9a920edd7e249797
```

The V7/V6C compile emitted only a `WARPS` unused-variable warning. No CUDA
context was created.

## Private full archive

The source/evidence archive is not in the repository. When available:

```sh
python3 -B tests/audit_release.py \
  --raw-archive /path/to/Qwen3VL_full_archive_20261125_185035
```

The archive was verified on 2026-11-27:

- 5,859 ZIP entries, 5,856 `source_tree/` files plus three metadata files;
- 522 MB extracted; no absolute paths, traversal, symlinks, encryption,
  nested archives, or duplicate names;
- `sha256sum -c FILE_SHA256SUMS.txt`: all 5,856 files passed, 0 failures;
- release audit: 65 source snapshots and 130 evidence files matched;
- private archive evidence hashes: PASS.

The archive's `README_PRIVATE.txt` says the material is private and must not
be pushed to GitHub.

## CPU audit

From the repository root:

```sh
python3 -B tests/audit_release.py
python3 -B -m unittest discover -s repro/tests -v
```

The audit is standard-library-only and checks:

- all 185 public-candidate files, including `.gitignore` and nested `scripts/audit/`
  and `scripts/build/` source files;
- file type/size, UTF-8 syntax, JSON/CSV/TOML structure;
- Markdown local links;
- sensitive path/token patterns;
- source and evidence hashes;
- 16 unique public claim IDs;
- serving rows, open-loop counts, quality counts, McNemar arithmetic;
- LM Head source hashes, latency ratios, and NCU instruction arithmetic.

It prints `NOT_TESTED CUDA device execution...` even on success. A CPU pass
must not be described as a GPU numerical or serving pass.

## Native build

The historical build used ad-hoc `nvcc` commands. The CMake file is new
packaging, not a recovered historical build.

```sh
cmake -S . -B build/cmake
cmake --build build/cmake --parallel 2
```

CMake 3.16 does not know the CUDA17 dialect flag, so the file adds
`-std=c++17` explicitly on that version. It targets `sm_86`.

For CUTLASS:

```sh
cmake -S . -B build/cmake \
  -DQWEN3VL_BUILD_CUTLASS=ON \
  -DCUTLASS_INCLUDE_DIR=/path/to/pinned/cutlass/include
cmake --build build/cmake --parallel 2
```

No CUTLASS headers were present locally, so this target remains NOT_TESTED.

## GPU environment

Historical observations:

- Python 3.12.14; PyTorch 2.13.0+cu129; Triton 3.7.1; vLLM 0.28.0.
- CUDA toolkit 12.6 was used for the standalone LM Head probe; runtime CUDA
  was 12.9.
- One visible RTX 3090, sm_86; the server exposes two cards but performance
  claims use one visible device.
- WSL2; clock mode is an operator declaration, not a lock assertion.

The exact wheels, vLLM patch, driver, and CUTLASS commit are not recovered in
installable form. Do not claim that a fresh pip install reproduces the
historical numbers.

## Portable dry runs

```sh
python3 -B -m repro build --target v7 --dry-run
python3 -B -m repro serve --backend b2 --mode graph --dry-run
python3 -B -m repro doctor --backend b2
```

`doctor` returns 2 when torch/triton/vLLM, model files, native libraries, or
a real GPU UUID are missing. That is expected on a CPU-only reviewer machine.

## GPU commands not executed here

Create a local config from [`repro/config.example.toml`](../repro/config.example.toml)
and supply:

- an authorized local Qwen3-VL snapshot;
- a real GPU UUID;
- a compatible nvcc and library path;
- optionally a pinned CUTLASS include.

Then:

```sh
export QWEN3VL_REPRO_CONFIG="$PWD/repro/config.local.toml"
python3 -m repro build --target v7
python3 -m repro correctness --backend b2 --m 1 4 --graph
python3 -m repro bench --backend b2 --m 4 --mode graph --samples 30
```

The `repro/` harness is a clean-room engineering adaptation. It is not the
private historical controller and it does not include the model, prompts,
raw telemetry, or exact vendor patch. The command list is a path for an
authorized GPU server, not a claim of local execution.

## Missing inputs

- Qwen3-VL model weights/tokenizer/images.
- ChartQA/OmniDocBench source assets and full question text.
- The exact private wheel set and vLLM patch.
- CUTLASS headers and the exact upstream commit.
- Original raw telemetry and the private controller.
- The old unlocked quality/pressure jobs (the archive has only 11 hardware/CPU
  jobs, one RUNNING, and 12 NOT_RUN).

## Status rule

Historical results with source/evidence hashes are `AVAILABLE`. A target that
compiled on the host is `BUILD_VERIFIED`. A CUDA kernel that did not run on a
device is `NOT_TESTED`. A full benchmark that was not rerun is `NOT_RUN`.
These labels are not interchangeable.
