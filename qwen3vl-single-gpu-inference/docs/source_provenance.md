# Source provenance and recovery boundaries

## Archives examined

| Archive | Size | SHA256 | Use |
|---|---:|---|---|
| `Qwen3VL_full_archive_20261125_185035.zip` | 57,531,476 B | `c68830a79a2c8056f3c698c18c1190a17928c456f099dc9f4deced9d8bcdd44d` | primary source/evidence archive |
| `Qwen3VL_面试与项目总结_v7.zip` | 50,821 B | `3e3f699dd8a1809684b1878b1f1ceab60f4a7f94f4a2d3b2c637741ca117a69a` | interview/teaching documents and CPU teaching checks |
| `Qwen3VL_portfolio_release_candidate.zip` | 319,967 B | `8cf9314902856372d0018ff3ba629789dbc5a39c202a499b5bca89d81a7098f2` | earlier portfolio release |
| `Qwen3VL_portfolio_release_candidate_v2.zip` | 549,800 B | `2ca11897ae69dd05287299da42f5061c47c0ce4f442e0e80ba46966d7283c99b` | v2 portfolio release |

The full archive was audited before extraction:

- 5,859 entries, no directory entries in the ZIP listing;
- no absolute paths, `..` traversal, symlinks, encryption, nested archives, or
  duplicate names;
- 5856 source-tree files plus `EXPORT_MANIFEST.json`, `README_PRIVATE.txt`,
  and `FILE_SHA256SUMS.txt`;
- 522 MB extracted (528 MB apparent);
- all 5,856 `FILE_SHA256SUMS.txt` checks passed (`0 FAILED`);
- archive declared `private_review_only: true`.

The full archive is **not** in this repository. The release includes only
small source snapshots, aggregate results, and sanitized summaries.

## What was recovered

The archive contains, among other things:

- 37 `.cu`, 7 `.cpp`, 626 `.py`, 214 `.csv`, 2,588 `.json`, 384 `.jsonl`,
  1,148 `.log`, 34 `.sh`, and 87 `.md` files under `source_tree/`;
- the current and old-unlocked Final Auto directories;
- CUDA V0–V7 and V6 family sources;
- Triton W8A8, Custom Op, graph audit, and vLLM adapters;
- LM Head V2/char4/vec4 source, JIT bindings, NCU metrics, and final probe
  results;
- scheduler, open-loop, quality, and hardware telemetry artifacts.

Recovery categories used by the release audit:

1. **Final recommended backend**: B2 Dynamic `mlp_w8_pilot`, dynamic Triton
   W8A8, W8A8 common helpers, strict activation.
2. **Independent CUDA/CUTLASS candidates**: V7 Gate/Up, V6 family, CUTLASS
   bridge, validated lab.
3. **Historical optimization**: EXP-015/016/017, microbench and compiler
   drivers.
4. **Correctness/regression**: CUTLASS INT32 reference, custom-op tests, graph
   tests, quality harness.
5. **Microbenchmark**: PACED/DENSE MLP drivers and dispatch candidates.
6. **Serving**: performance/ablation/open-loop/quality lab and final
   controller.
7. **Experiment controller and audit**: Final Auto, telemetry recovery,
   release audit.
8. **Rejected/unsuccessful**: EXP-047 V2 decode, B6 graph coverage failure,
   native W8 schema failure, WSL2 UVA path.
9. **Teaching/pseudocode**: v7 teaching docs and `practice_cpu.py`; not treated
   as server source and not mixed into the implementation.
10. **Third-party**: no upstream Qwen/vLLM/PyTorch/Triton/CUTLASS source tree
    is vendored.

## Version relationships and conflicts

The release preserves historical duplicates when they represent genuinely
different snapshots. Important cases:

- `integration/vllm/b5/*` and `integration/vllm/hybrid/*` are mostly the same
  B5/Hybrid overlay; `runtime_policy.json` differs intentionally (B4 vs B5).
- `integration/vllm/dynamic/mlp_w8_pilot/__init__.py` differs from the
  Hybrid overlay: B2 uses the Dynamic plugin, B4/B5 use the adapter/custom-op
  path.
- `benchmarks/compiler/custom_op/hybrid_ops.py` is the 08B historical out-op;
  `integration/vllm/hybrid/hybrid_ops.py` is the 09B integration snapshot.
- `benchmarks/microbench/hybrid/w8a8_common.py` differs from the integration
  version because the microbenchmark lab and the serving integration evolved
  separately.
- `kernels/cuda/w8_v7.cu` and `repro/cuda/w8_v7.cu` are byte-identical
  duplicates; the same is true for the CUTLASS bridge/lab and `w8_backend`.
- `results/serving/performance_lab.py` and
  `results/serving/performance_lab_reference.py` are identical candidate
  copies; both are marked `redacted` in the source manifest because their
  archive hash differs from the candidate hash.
- `small source` redactions preserve or record the exact archive versus
  candidate hashes in `results/source_manifest.json`. They are not silent
  overwrites.

The release does **not** declare a single “latest” file by modification time.
The source manifest, experiment number, role, and hash win over mtime.

## Missing or external dependencies

The following are intentionally absent or not recoverable as a single
installable pin:

- Qwen3-VL-8B-Instruct weights, tokenizer, and image assets;
- ChartQA images/gold payloads and OmniDocBench images;
- the exact PyTorch/Triton/vLLM wheels and the vLLM fork/patch;
- a pinned CUTLASS include directory (CUTLASS is not vendored);
- the original private historical controller and full raw telemetry;
- `Qwen3VL_final_auto_delta_private.zip` (not found);
- `Qwen3VL_完整单卡推理优化教学手册_v2.0.md` (not found);
- the exact 528 MB full archive in this repository (deliberately excluded);
- a fully restored CMake history: the added `CMakeLists.txt` is **new
  packaging**, not a historical build file.

The external private archive did contain the old unlocked Final Auto raw
job artifacts for 11 jobs, but not the missing quality/pressure jobs. That
does not complete the 24-job plan.

## Final Auto status

| Batch | Report-level | Raw request artifacts | Quality/pressure |
|---|---|---|---|
| current `kernel01_final_auto_v1` | 24/24 PASS | present for the current run | 384 quality predictions; 1,920 pressure requests |
| unlocked `kernel01_final_auto_unlocked` | 11 PASS + 1 RUNNING + 12 NOT_RUN | 11 hardware/CPU job directories | absent |
| two-batch plan | 48 jobs | not all present | not all present |

Therefore:

- `24/24` is a **current batch** report-level statement;
- `11/24` is the unlocked checkpoint, not a second full run;
- `48` is a plan capacity, not an acceptance result.

## LM Head recovery

The full archive allowed a scoped recovery:

- exact V2 baseline source;
- char4-only and char4+float4 vec4 probe source;
- JIT binding;
- final benchmark result with clock logs and correctness;
- NCU key metrics with instruction counts.

The 2.159× BF16/vec4 and 74.7% global-load instruction reduction are now
traceable, but remain single-kernel measurements. They do not enter the main
MLP serving table. See [`lm_head_kernel.md`](lm_head_kernel.md).

## Release rule

Every public performance number must link to a CSV/JSON table or a source
file and must state its protocol. When a number cannot be traced, it is
removed or marked NOT_TESTED rather than repaired from memory.
