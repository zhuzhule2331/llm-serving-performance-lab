# Open-loop SLO and goodput / 开环负载

Final Auto: each offered rate runs for 20 s, 20% image, max 32 outstanding. SLO: TTFT ≤500 ms, TPOT ≤40 ms/token, E2E ≤3000 ms, max SSE content gap ≤250 ms. Client waiting is included. Public tables retain counts, not exact per-request latency; no TTFT/TPOT percentiles are inferred.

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

2 req/s × 40 s per window, two windows per configuration; mixed trace and class-specific SLO. Window goodput counts completed-in-window SLO requests; offered SLO includes drain; rejections/timeouts remain in denominator.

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
