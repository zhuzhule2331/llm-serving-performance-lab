# Pipeline Parallel PP2

## What is included

- `patch/pp_patch.diff` — the exact one-line upstream patch used to add
  `architectures=["Qwen3ForCausalLM"]` to the PP worker config call; upstream reference:
  vLLM PR #43272.
- `overlay_sitecustomize.py` — the actual narrow import hook from R7; it redirects only
  `vllm.model_executor.models.qwen3_vl`.
- `partition_overlay_sitecustomize.py` — a cleaned path-independent version of the partition
  tracing hook.
- `patch/partition_patch.diff` — the tracing suffix for `get_pp_indices`; no computation
  change.
- `contracts/` — sanitized hashes and scope records.

The full 117 KiB patched upstream `qwen3_vl.py` is **not** copied. Only the exact upstream
patch and the project's hook are public.

## Layer partitions

R7 worker attestation confirms `[0,16)/[16,36)` and `[0,20)/[20,36)`. R6 used 18/18.

| Partition | Text C=16 throughput | Gate |
|---|---:|---|
| 16/20 | 184.12 tok/s | 0/20 combinations |
| 20/16 | 212.58 tok/s | 0/20 combinations |
| 18/18 R6 | 201.06 tok/s | H baseline |

The apparent 20/16 point advantage is not promoted: the worst wave ratio was 1.042, below
the 1.05 gate. See `docs/pipeline_parallelism.md`.

## Timeline boundary

The whole-capture trace summary is not a steady-state microbatch measurement. The original
Nsight report/SQLite are local-only. Do not call the whole-window GPU idle fraction a
pipeline bubble.
