# Failure Analysis

## PP initialization

R5 PP2 jobs failed with `No model architectures are specified`. R6 patched only the
language-model config call through an isolated overlay, following upstream vLLM PR #43272.
The installed package remained unchanged. This is a real fix, not a claim that PP is
efficient.

## PP stage balance

R7 measured 16/20 and 20/16 partitions using worker PID and `get_pp_indices` attestation.
Both had 0/20 passing performance combinations. The 20/16 text C=16 point was 212.58 vs
201.06 tok/s (+5.73%), but the worst wave ratio was 1.042, below the 1.05 gate. Stage
balance is not promoted.

## PP timeline interpretation

The whole-capture PP trace has 1,761,619 and 1,767,440 kernels on the two GPUs and
148.097 s overlap, but includes initialization, warmup and evaluation. It is not a
steady-state pipeline bubble measurement. Raw Nsight files are local-only.

## Telemetry and skipped tasks

R7 TP2 W8 G32 was skipped after three retries with stale temperature telemetry. The last
GPU0 value was 67°C with age 109.8 s. This is a monitoring protection, not an OOM or an
overheating conclusion. Three context tasks were skipped because the real admitted case
count was below eight; no padding was allowed.

## NCCL ablation

All 20 R7 NCCL geometric means were below 1, and the planned A1/B1/B2/A2 order was broken by
an A1 retry. The result is a paired comparison, not a strict ABBA, and cannot be used to
promote a custom or tuned NCCL configuration.

## Missing source

MG02/MG03 communication source and native CUDA/C++ kernels are absent. Historical reports
and the R7 supervisor are preserved, but no communication kernel is reconstructed. Native
source status is `MISSING`.
