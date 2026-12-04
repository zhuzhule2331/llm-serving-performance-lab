# Open-loop SLO and goodput / 开环负载

## Final Auto SLO (20 s windows)

Each offered rate runs for 20 s, 20% image, max 32 outstanding; client waiting is included. Source: [scripts/kernel01_final_auto.py](../scripts/kernel01_final_auto.py) (blob `3435d2b62927…`, sha256 `e3f07ae1061289ae…`; decision line 222, aggregation line 246).

SLO constant (verbatim):

```python
SLO = dict(ttft_ms=500,tpot_ms=40,e2e_ms=3000,max_content_gap_ms=250)
```

| SLI | Threshold | Decision input |
| --- | --- | --- |
| TTFT | ≤500 ms | offered TTFT includes client queue |
| TPOT | ≤40 ms/token | client SSE estimate |
| E2E | ≤3000 ms | offered E2E includes queue |
| Max SSE content gap | ≤250 ms | max inter-content gap |

Per-request decision (verbatim):

```python
r['slo']=r['offered_ttft_ms']<=SLO['ttft_ms'] and r['tpot_ms']<=SLO['tpot_ms'] and r['offered_e2e_ms']<=SLO['e2e_ms'] and max(r['content_gap_ms'],default=0)<=SLO['max_content_gap_ms']
```

Goodput aggregation (verbatim):

```python
result=dict(rate=rate,offered=n,success=len(ok),rejected=sum(r.get('rejected',False) for r in rows),errors=n-len(ok)-sum(r.get('rejected',False) for r in rows),slo_good=good,slo_fraction=good/n,cohort_goodput=good/(end-t0),window_goodput=within/seconds,output_tok_s=sum(r['completion_tokens'] for r in ok)/(end-t0),clock_start=wall0,clock_end=now(),raw_sha256=sha(d/f'rate_{rate}.jsonl'))
```

**Metric distinctions.** SLI: measured latency/throughput quantity (TTFT, TPOT, E2E, content gap). Per-request SLO decision: threshold check on one request. Offered SLO Attainment: SLO-good / all offered requests, including rejections, timeouts and errors. Window Goodput: SLO-good requests completed inside the window / window seconds (20 s here). Cohort Goodput: SLO-good / (window + drain). Relative performance gate: paired throughput/latency-ratio test across matched runs (R6/R7), not an absolute SLO. 20 s windows only; no production 99%/99.9% long-run guarantee is validated.

## Final Auto open-loop table

| job | offered req/s | offered | success | rejected | SLO good | within window | SLO % | window req/s | cohort req/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pressure_R1_B2_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R1_B2_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.82 |
| pressure_R1_B2_omp4 | 9 | 180 | 180 | 0 | 90 | 90 | 50.00 | 4.50 | 3.95 |
| pressure_R1_B4_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R1_B4_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.82 |
| pressure_R1_B4_omp4 | 9 | 180 | 180 | 0 | 49 | 49 | 27.22 | 2.45 | 2.09 |
| pressure_R1_B5_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R1_B5_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.82 |
| pressure_R1_B5_omp4 | 9 | 180 | 180 | 0 | 55 | 55 | 30.56 | 2.75 | 2.43 |
| pressure_R2_B5_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R2_B5_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.82 |
| pressure_R2_B5_omp4 | 9 | 180 | 180 | 0 | 49 | 49 | 27.22 | 2.45 | 2.17 |
| pressure_R2_B4_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R2_B4_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.82 |
| pressure_R2_B4_omp4 | 9 | 180 | 180 | 0 | 52 | 52 | 28.89 | 2.60 | 2.29 |
| pressure_R2_B2_omp4 | 2 | 40 | 40 | 0 | 40 | 39 | 100.00 | 1.95 | 1.96 |
| pressure_R2_B2_omp4 | 5 | 100 | 100 | 0 | 100 | 96 | 100.00 | 4.80 | 4.83 |
| pressure_R2_B2_omp4 | 9 | 180 | 180 | 0 | 84 | 84 | 46.67 | 4.20 | 3.80 |

Source: [open CSV](../results/serving/open_loop.csv).

## JOINT-02 (separate protocol)

2 req/s × 40 s per window, 80 requests per window, two windows per configuration; mixed trace and class-specific SLO. Window goodput counts completed-in-window SLO requests; offered SLO includes drain; rejections/timeouts remain in denominator.

### Class SLO thresholds

| Class | Traffic share | Requests / 40 s window | TTFT SLO (ms) | E2E SLO (ms) |
| --- | --- | --- | --- | --- |
| image | 40% | 32 | ≤1000 | ≤2500 |
| short_text | 30% | 24 | ≤1000 | ≤3000 |
| long_text | 15% | 12 | ≤4000 | ≤6500 |
| long_output | 15% | 12 | ≤1500 | ≤10000 |

Thresholds and decision/aggregation code were recovered from the local historical archive `03-作品集/单卡推理优化/raw_archive/source_tree/vlm_teaching_lab/perf_lab/sched07f23_weighted_admission.py` (SHA256 `dcc12f56500660ce0ce07c38588fb744cc0d4afa26e53869eefa826597285d29`; not bundled in this repository). Decision and aggregation logic (reformatted from the archived source):

```python
ttft_slo, e2e_slo = SLO[item["kind"]]

slo_pass = (
    valid
    and ttft <= ttft_slo
    and e2e <= e2e_slo
)
```

```python
"window_goodput": round(
    sum(r["within_window"] for r in good)
    / window_s, 5
),
"cohort_goodput": round(
    len(good) / duration, 5
),
```

Recovery status: threshold values (1000/2500, 1000/3000, 4000/6500, 1500/10000 ms) and the decision/aggregation functions were recovered and hash-checked. **The original rationale for choosing these threshold values was not found in the local archive; it is not reconstructed, and no post-hoc justification is presented as historical evidence.**

J7 vs J0: 8.06× Window Goodput (1.6125 vs 0.2000 req/s), 27/160 actively rejected, 83.125% offered SLO. J4: 0 rejected, 85.00% offered SLO, 8.00× Window Goodput. 40 s windows only; not long-term capacity.

### All JOINT-02 windows

| Config | Phase | Variant | Budget | Policy | Offered | Rejected | Timeouts | SLO passed | Window goodput | Cohort goodput |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J0 | 1 | BF16 | 8192 | native | 80 | 0 | 9 | 8 | 0.2000 | 0.1420 |
| J3 | 1 | BF16 | 8192 | cap4 | 80 | 30 | 0 | 47 | 1.1250 | 1.0473 |
| J5 | 2 | DYNAMIC | 8192 | cap4 | 80 | 13 | 0 | 67 | 1.6250 | 1.5755 |
| J1 | 2 | DYNAMIC | 8192 | native | 80 | 0 | 0 | 66 | 1.5750 | 1.4871 |
| J4 | 3 | DYNAMIC | 2048 | native | 80 | 0 | 0 | 69 | 1.6250 | 1.5736 |
| J7 | 3 | DYNAMIC | 2048 | cap4 | 80 | 15 | 0 | 65 | 1.5750 | 1.5373 |
| J6 | 4 | BF16 | 2048 | cap4 | 80 | 28 | 0 | 51 | 1.2000 | 1.1460 |
| J2 | 4 | BF16 | 2048 | native | 80 | 0 | 15 | 8 | 0.2000 | 0.1382 |
| J2 | 5 | BF16 | 2048 | native | 80 | 0 | 11 | 8 | 0.2000 | 0.1442 |
| J6 | 5 | BF16 | 2048 | cap4 | 80 | 30 | 0 | 48 | 1.1500 | 1.0740 |
| J7 | 6 | DYNAMIC | 2048 | cap4 | 80 | 12 | 0 | 68 | 1.6500 | 1.6123 |
| J4 | 6 | DYNAMIC | 2048 | native | 80 | 0 | 0 | 67 | 1.5750 | 1.5207 |
| J1 | 7 | DYNAMIC | 8192 | native | 80 | 0 | 0 | 67 | 1.6000 | 1.5112 |
| J5 | 7 | DYNAMIC | 8192 | cap4 | 80 | 14 | 0 | 66 | 1.6000 | 1.5562 |
| J3 | 8 | BF16 | 8192 | cap4 | 80 | 31 | 0 | 48 | 1.1500 | 1.0790 |
| J0 | 8 | BF16 | 8192 | native | 80 | 0 | 11 | 8 | 0.2000 | 0.1393 |

Source: [joint CSV](../results/serving/joint02.csv) · [protocol](benchmark_protocol.md). No reconstructed latency percentiles.
