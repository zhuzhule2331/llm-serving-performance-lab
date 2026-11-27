# Sanitized LM Head evidence

This directory is deliberately separate from the MLP serving evidence.

**Scope:** one INT8 LM Head GEMV at shape `151936 × 4096`, compared with a
same-process BF16 `torch.mm` and an INT8 vec4 probe. The activation in the
reported run is synthetic BF16-rounded. This is not a full-model or serving
result.

- `final_bench_results.summary.json`: sanitized from the private archive;
  absolute server paths removed. Contains 12-round median statistics,
  per-measurement times, clock-log strings, correctness checks, and the
  `bf16_div_vec4 = 2.159` ratio.
- `ncu_key_metrics.json`: NCU metrics for V2, char4-only, and vec4. The
  source of the global-load instruction count is
  `sass__inst_executed_global_loads`:
  - V2: 39,047,552
  - char4-only: 24,461,696
  - vec4: 9,875,840
  - V2→vec4 reduction: 74.708%
- `source_manifest.json`: archive paths and hashes for the files used here.

Do not combine `2.159×` (single LM Head latency) with the MLP serving
throughput or the 09C2 memory/KV numbers. See
[`docs/lm_head_kernel.md`](../../docs/lm_head_kernel.md) for the full
boundaries.
