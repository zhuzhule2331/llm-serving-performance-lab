# Historical experiment boundary

The private full archive contains thousands of raw logs and telemetry files.
They are not copied into this public candidate. This directory is a pointer to
the evidence class, not a replacement for the archive.

Use `results/evidence_manifest.json` and
[`docs/source_provenance.md`](../../docs/source_provenance.md) to trace a
historical experiment. The main categories are:

- `EXP-002/003/005`: image/workload and vision-attention observations;
- `EXP-006/007/012/013`: GPU/Nsight/Nsight Compute and LM Head identification;
- `EXP-015/016/017`: W8A16/W8A8 numerical labs;
- `EXP-026`: early Single Resident memory observation;
- `EXP-047` and the V6 family: rejected/alternate kernel reductions;
- `EXP-064/077/085J`: eager regression and graph-matched ABBA;
- `EXP-086/087` and `E5K–E5S`: dynamic-M and quality work;
- `SCHED-04/07`: token budget, admission, open-loop;
- `JOINT-01/02/03`: quality and factorial;
- `09B–09D`, `Final Auto`: vLLM integration and final service runs;
- LM Head `int8_lmhead_*` and `int8_vec4_*`: separate single-kernel probe.

The `Qwen3VL_面试与项目总结_v7.zip` teaching package is also not server
source. Its `practice_cpu.py` is a synthetic/teaching check and must not be
used as a substitute for the CUDA implementation or raw GPU evidence.

The private archive was verified by `FILE_SHA256SUMS.txt` during the release
review. It is not distributed here.
