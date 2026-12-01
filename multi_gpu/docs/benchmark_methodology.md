# Benchmark Methodology

## Protocol

The frozen R6/R7 service protocol uses Qwen3-VL-8B-Instruct, 32 output tokens,
`temperature=0`, `ignore_eos=true`, SSE with a terminal `DONE`, server-side
`usage.completion_tokens == 32`, and `finish_reason=length` for performance requests.
Quality evaluation is separate and uses natural EOS with up to 64 output tokens.

Client metrics:

- **TTFT:** first content chunk minus request start;
- **TPOT:** `(last content time - first content time) / (output_tokens - 1)`;
- **E2E:** final response time minus request start;
- **throughput:** summed output tokens divided by measured wall time;
- **P50/P95:** nearest-rank over the wave/request samples.

Network and SSE chunking make TPOT a client-side approximation. The samples are small;
P95 is descriptive.

## R6 fixed pool

R6 used 32 short, 32 long, 32 ChartQA-image and 32 mixed requests, in two waves per
configuration, at client concurrency 1/2/4/8/16. The 64-case ChartQA cohort and corpus hash
are frozen. Mixed order is text→image→long→image.

## R7 saturation pool

R7 uses four new 128-request pools (text, long, image, mixed). Each combination has two
waves of 128; the same pool is reused across the two waves, so this is not 256 unique
samples. Global concurrency is 16/32/64/128; each replica has `max_num_seqs=32`.
The three context tasks were skipped because fewer than the required eight real admitted
cases existed at 4K/8K/16K/32K. No synthetic padding was used.

## Paired gate

A candidate passes a two-wave gate only when:

- sample IDs and prompt/output token counts match;
- each wave's throughput ratio is at least 1.05;
- each wave's TTFT P95 and TPOT P95 ratio is at most 1.10;
- when `matched_runner` is required, the runner matches.

The gate is per workload/concurrency combination. A task's `PASS` means execution and
artifact completeness; it does not mean every performance combination passed.

## Evidence grade

- **A:** final R7 aggregate CSV/JSON or R6 aggregate/log evidence verified against the
  R6 archive (236/236 artifact hashes).
- **H:** R5 record or a transcribed value whose original archive is absent. R6 values
  that use an inherited R5 baseline remain qualified as comparisons, but the R6 arm and
  R6 tables are A.
- **D:** derived arithmetic.
- **N:** not completed or not implemented.

Do not compare values across protocols, output lengths, or topologies merely because the
unit is tok/s.
