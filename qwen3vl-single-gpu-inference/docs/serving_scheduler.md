# Serving optimization and SLO accounting

## Two different benchmark families

| Family | What is controlled | What is measured |
|---|---|---|
| Closed-loop fixed concurrency | wave size C, input/output shape | throughput, TTFT/TPOT/E2E percentiles |
| Open-loop offered load | arrival rate, outstanding cap | admitted/rejected/timeout, SLO goodput, tail latency |

A fixed-concurrency throughput gain is not an open-loop capacity claim. The
repository keeps the two tables separate and does not add their percentages.

## Chunked-prefill budget

Chunked prefill splits a long prompt into scheduled chunks; the token budget
controls how much work one scheduler step may contain. In the SCHED-04 series,
changing the mixed workload from 8192 to 2048 reduced the per-request maximum
content-gap mean from 1,383.283 ms to 668.467 ms (**−51.68%**) while
throughput stayed approximately flat (40.810 → 40.971 tok/s). The reduction is
a mean of a content-gap metric, not a P95 and not an exact token-interval
measurement. 2048 met the strict 750 ms target in 10/10 tested cases; 2560 had
higher throughput but did not meet the target.

## Admission control

The fixed-cap, TTFT-feedback, and cost-weighted admission policies are
implemented in the **client/load-generator layer** (the historical drivers in
[`benchmarks/serving/performance_lab.py`](../benchmarks/serving/performance_lab.py)
and [`scripts/kernel01_final_auto.py`](../scripts/kernel01_final_auto.py)).
They admit or reject offered requests before the request enters vLLM's native
scheduler. They do **not** rewrite vLLM's internal scheduler, and native vLLM
batching, paged KV, and chunked prefill remain in use.

The SCHED-07 work compares:

- native vLLM admission;
- a fixed in-flight cap;
- a TTFT-feedback adaptive cap;
- a count-plus-cost weighted policy.

The key measurement lesson is that admission can improve SLO goodput by
rejecting work. Reporting only admitted requests hides that cost. The project
therefore keeps `offered`, `rejected`, `timeout`, `good`, and `window
goodput` in the same table.

## JOINT-02 factorial

JOINT-02 crosses:

```text
W:       BF16 / W8
Budget:  8192 / 2048
Admission: native / cap4
```

Each point used two 40 s windows at 2 offered req/s with a frozen mixed trace:
40% image, 30% short text, 15% long text, 15% long output. SLO thresholds were
category-specific; see [`benchmark_protocol.md`](benchmark_protocol.md).

| Point | Configuration | Window goodput | Offered SLO | Rejected | Timeouts |
|---|---|---:|---:|---:|---:|
| J0 | BF16 / 8192 / native | 0.20 req/s | 10% (16/160) | 0 | 20 |
| J4 | W8 / 2048 / native | 1.60 req/s | 85% (136/160) | 0 | 0 |
| J7 | W8 / 2048 / cap4 | 1.6125 req/s | 83.125% (133/160) | 27/160 | 0 |

The W8 main effect and the admission main effect are not additive. The
archived contrast `W×A = −0.9125` shows a negative interaction: after W8,
the marginal benefit of cap4 becomes smaller because the service capacity and
arrival rate bound the result. J4 is the high-admission, zero-rejection
operating point; J7 is the lower-tail-latency point with active rejection.

## Final Auto current batch

The current batch has 24 jobs reported PASS:

- 6 hardware jobs;
- 6 CPU jobs;
- 6 quality jobs (384 predictions);
- 6 pressure jobs (1,920 offered requests);
- 588 fixed-concurrency requests.

At 9 offered req/s, two-round mean window goodput was B2 4.350, B4 2.525, B5
2.600 req/s. B2 led this high-load point; B4/B5 do not become general
replacements based on their C=1 microbenchmark wins.

## Clock and timebase caveats

- The clock mode is an operator declaration; no lock was mutated or asserted.
- Pressure start/end pairs include wall/monotonic deviation flags.
- Some old unlocked fixed-concurrency waves have severe ratios and are marked
  `TIMEBASE_REVIEW_REQUIRED`.
- The current and unlocked batches are not merged into a causal single number.
- OMP=4 is an engineering default; the CPU sweep does not establish a global
  optimum.

## Source and evidence

- [`benchmarks/serving/performance_lab.py`](../benchmarks/serving/performance_lab.py)
- [`benchmarks/serving/ablation_lab.py`](../benchmarks/serving/ablation_lab.py)
- [`scripts/kernel01_final_auto.py`](../scripts/kernel01_final_auto.py)
- [`results/serving/joint02.csv`](../results/serving/joint02.csv)
- [`results/serving/open_loop.csv`](../results/serving/open_loop.csv)
- [`results/serving/final_fixed_concurrency.csv`](../results/serving/final_fixed_concurrency.csv)
- [`docs/final_auto_review.md`](final_auto_review.md)

## Limits

- 20 s and 40 s windows are short; this is not a long-term capacity certification.
- Offered TTFT includes client scheduling delay.
- SSE content gaps are not exact token timings.
- J7's 8.06× is not a no-cost throughput gain; it includes 27/160 rejections.
- The unlocked batch is incomplete and is not a second current-batch run.
