# Latency benchmark evidence / 延迟性能证据

Historical data views generated from pinned public Git blobs; no new GPU run. All quantities below preserve experiment-specific semantics.

| Comparison | Concurrency | Avg Input Tokens | Output Tokens | Output tok/s | TTFT P95 (ms) | TPOT P95 (ms/tok) | E2E P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Single GPU B1→B2 TEXT C1 | 1 | 34.00 | 48 | 37.07 → 58.68 (+58.3%) | 73.10 → 60.87 (-16.7%) | 27.37 → 16.25 (-40.6%) | 1356.92 → 824.21 (-39.3%) |
| Single GPU B1→B2 TEXT C8 | 8 | 33.50 | 48 | 273.53 → 411.07 (+50.3%) | 163.71 → 100.64 (-38.5%) | 27.54 → 17.85 (-35.2%) | 1411.00 → 938.68 (-33.5%) |
| TP2 BF16→W8 G16 TEXT C8 | 8 | 190.03 | 32 | 230.20 → 302.62 (+31.5%) | 507.28 → 422.83 (-16.6%) | 31.63 → 23.41 (-26.0%) | 1147.88 → 877.11 (-23.6%) |
| TP2 BF16→W8 long C8 | 8 | 1221.81 | 32 | 77.34 → 99.11 (+28.1%) | 2479.66 → 2005.74 (-19.1%) | 99.55 → 78.35 (-21.3%) | 3944.89 → 3099.85 (-21.4%) |
| TP2 BF16→W8 image C8 | 8 | 474.53 | 32 | 107.41 → 122.49 (+14.0%) | 2052.39 → 1743.47 (-15.1%) | 61.50 → 58.96 (-4.1%) | 2738.08 → 2293.85 (-16.2%) |
| DP2 RR→COST G32 mixed C32 | 32 | 590.93 | 32 | 239.45 → 266.25 (+11.2%) | 2989.82 → 2439.89 (-18.4%) | 199.42 → 112.48 (-43.6%) | 7820.36 → 4823.99 (-38.3%) |

## Workload characterization

![Average input length by experiment workload](workload_lengths.svg)

| Experiment workload | Avg input (tok/req) | Avg output (tok/req) | Formal requests (executed) | Prompt tokens (executed) | Completion tokens (executed) |
| --- | --- | --- | --- | --- | --- |
| 09C2 TEXT | 33.62 | 48.00 | 390 | 13110 | 18720 |
| 09C2 IMAGE | 95.00 | 32.00 | 100 | 9500 | 3200 |
| 09C3 TEXT | 33.62 | 48.00 | 234 | 7866 | 11232 |
| 09C3 IMAGE | 95.00 | 32.00 | 60 | 5700 | 1920 |
| R6 text | 190.03 | 32.00 | 1760 | 334455 | 56320 |
| R6 long | 1221.81 | 32.00 | 1760 | 2150390 | 56320 |
| R6 image | 474.53 | 32.00 | 1760 | 835175 | 56320 |
| R6 mixed | 598.66 | 32.00 | 1760 | 1053635 | 56320 |
| R7 sat text | 328.98 | 32.00 | 4096 | 1347488 | 131072 |
| R7 sat long | 1249.73 | 32.00 | 4096 | 5118880 | 131072 |
| R7 sat image | 485.96 | 32.00 | 4096 | 1990496 | 131072 |
| R7 sat mixed | 590.93 | 32.00 | 4096 | 2420448 | 131072 |

Execution requests repeat fixed pools: R6 replays four 32-entry pools; R7 saturation replays four 128-entry pools. Frozen-pool entries, G16/G32 configurations and admission bins are in [the multi-GPU report](../../multi_gpu/docs/latency_benchmark.md). Totals are not re-added from per-round, gate or comparison tables; 09C2/09C3 cannot be reconstructed as frozen-pool entries from the aggregate CSV.

## Public aggregate matrix footprint

Scope: the 09C2, 09C3, R6 and R7 public aggregate matrices only (`closed_loop.csv`, `r6_matrix.csv`, `r7_saturation_matrix.csv`). Open-loop, JOINT-02, per-round, Final Auto, gate/comparison and historical Scheduler/LM-Head tables are excluded. These are executed-workload counts, not a cross-pool Sample-ID de-duplicated measure.

| Metric | Count |
| --- | --- |
| Aggregate performance rows | 452 |
| Formal requests | 28,304 |
| Prompt tokens | 17,773,725 |
| Completion tokens | 915,712 |
| Cumulative input+output tokens | 18,689,437 |

Completion tokens use the frozen 32-output protocol length for R6/R7.

## Charts

![Single GPU P95](single_gpu.svg)

![Single GPU P50](single_gpu_p50.svg)

![TP2 P95](tp2.svg)

![TP2 P50](tp2_p50.svg)

![DP routing](dp_routing.svg)

![DP saturation](dp_saturation.svg)

![Average input length](workload_lengths.svg)

## Detailed tables

- [Single GPU: 09C2/09C3 all conditions](../../qwen3vl-single-gpu-inference/docs/latency_benchmark.md)
- [Single GPU: all per-round / Final Auto jobs](../../qwen3vl-single-gpu-inference/docs/latency_rounds.md)
- [Open-loop SLO and goodput](../../qwen3vl-single-gpu-inference/docs/latency_open_loop.md)
- [Multi-GPU: TP2, DP2 and PP2 comparisons](../../multi_gpu/docs/latency_benchmark.md)
- [R6 full matrix](../../multi_gpu/docs/latency_r6_full.md)
- [R7 full matrix](../../multi_gpu/docs/latency_r7_full.md)
- [Independent Scheduler and LM Head results](historical_latency.md)
- [Source manifest](source_manifest.json)

## Interpretation

TTFT is first SSE content latency; TPOT is per-request first-to-last SSE content duration divided by output-token count minus one (with the protocol-specific guard). E2E includes completion. P50/P95 are request-level descriptions, not production latency guarantees. Single-GPU 09C2 and R6/R7 use different input/output lengths, percentile conventions and workloads; do not compare across protocols to claim acceleration. DP mixed C32 improves tail latency but increases median latency. Open-loop files do not preserve exact per-request TTFT/TPOT; missing percentiles remain missing.

Validate the published views with `python3 docs/latency_benchmark/generate.py --repo . --check` from the repository root.
