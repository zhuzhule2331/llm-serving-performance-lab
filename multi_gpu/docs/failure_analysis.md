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

## Partial source recovery

MG02/MG03 source has been recovered from the private supplement: the MG02 generator and
drivers, the native MG03 worker and its PyTorch reference, and the MG03 launcher payloads.
The files are under `communication/source/` with SHA256 provenance.

This is not a full runtime reconstruction:

- the private `custom.cu` and `watch.py` baseline for MG02 is still absent;
- no original MG02 `source_sha256.txt` or controller log was found, so the recovered
  generator cannot be tied to the communication table's run identity;
- MG03 source and launcher payloads are byte-equal, but no GPU result/log was recovered;
- the communication table and all MG02/MG03 numbers remain H-grade.

Status: `SOURCE_RECOVERED_RUNTIME_HASH_UNVERIFIED` for MG02 and
`SOURCE_PAYLOAD_VERIFIED_RUNTIME_UNVERIFIED` for MG03. No overlap or communication
speedup is claimed.

## Pure-W8 gate exceptions

The same-G16 R6 pure-W8 comparison passes 18/20 combinations. It fails image C=16
(0.9618× throughput, worse TTFT) and text C=2 (throughput passes, but max-wave TTFT ratio
1.1269 exceeds 1.10). A headline speedup does not imply every concurrency passes.
