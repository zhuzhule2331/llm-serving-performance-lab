# Pipeline Parallelism

## Upstream initialization fix

R5 PP2 workers failed with `No model architectures are specified`. R6 isolated the issue to
the missing language architecture when constructing the PP worker model config. The small
patch is:

```diff
-                vllm_config=vllm_config.with_hf_config(config.text_config),
+                vllm_config=vllm_config.with_hf_config(config.text_config, architectures=["Qwen3ForCausalLM"]),
```

This follows upstream vLLM PR **#43272**. The project uses a narrow import hook (`sitecustomize`)
to redirect only `vllm.model_executor.models.qwen3_vl`; the installed package is not modified.
The full 117 KiB patched upstream file is deliberately not copied into this repository.
See `pipeline_parallel/patch/pp_patch.diff`.

## Layer partitions

The actual R7 worker attestation uses `get_pp_indices` and per-worker PID identity:

| Partition | Worker 0 | Worker 1 |
|---|---|---|
| 16/20 | layers [0, 16) | layers [16, 36) |
| 20/16 | layers [0, 20) | layers [20, 36) |
| 18/18 | default equal split | default equal split |

The R6 config did not set an explicit `VLLM_PP_LAYER_PARTITION`; 18/18 is the default
equal split, not a separate PID-level partition trace. The R7 16/20 and 20/16 rows have
the explicit tracing suffix and worker attestation.

R7 text C=16 throughput was 184.12 tok/s (16/20) and 212.58 tok/s (20/16); the R6 18/18
result was 201.06 tok/s. These are different protocols/batches and are not a strict ABBA
ranking. The 20/16 pairwise gate result was 0/20; the stage-balance claim is not promoted.

The R6 archive independently supports the R6 PP2 run: `Worker_PP0/Worker_PP1` are present,
each stage reports 9.02 GiB model loading, the KV cache is 128,432 tokens, and the R6
quality matrix records 58/64 for `PP2_G16`. The R6 PP2 contract is published as
`pipeline_parallel/contracts/r6_pp_patch_contract.json`; the full 117 KiB patched
`qwen3_vl.py` remains omitted.

## Timeline boundary

`data/pp_trace_summary.json` records GPU0 **1,761,619** kernels and GPU1
**1,767,440** kernels; per-GPU union spans are **175.444 s** and **153.579 s**, with
**148.097 s** intersection. The intersection shows concurrent GPU kernel activity, but the
capture includes initialization, warmup and evaluation. It does **not** identify a
steady-state microbatch pipeline or a request-level bubble.

The raw `.nsys-rep` (169,780,083 B) and `.sqlite` (436,039,680 B) are local-only and not
included. The local R7 container is **245,004,235 bytes** (about 234 MiB / 245 MB), not a
223 GB archive; it was not unpacked wholesale. No other 223 GB research archive is known
in the workspace.

## Not implemented

- true microbatch scheduling with multiple in-flight batches;
- PP W8 stage-local quantization;
- async stage transfer tuning;
- real long-context PP training.
