# Claims and evidence

This is the human-readable companion to
[`results/claims_evidence.csv`](../results/claims_evidence.csv). The CSV is
authoritative for exact paths, raw values, and the “excluded claim” column.
Every performance statement below states its protocol and limitation.

## MLP residency and serving

| ID | Claim | Baseline → candidate | Protocol | Code / evidence | Limit |
|---|---|---|---|---|---|
| C01 | Model-loading memory | 16.65 → 11.59 GiB | 09C2 startup logs, B1 vs B2, two rounds | [`runtime_memory.csv`](../results/serving/runtime_memory.csv) | loading memory, not peak |
| C02 | KV token capacity | 9,600 → 46,400/46,384 | 09C2 same 85% budget | [`runtime_memory.csv`](../results/serving/runtime_memory.csv) | token capacity, not concurrency |
| C03 | TEXT C=1 throughput | 37.074 → 58.682 tok/s | 09C2 B1 BF16 Graph vs B2 W8 Graph | [`closed_loop.csv`](../results/serving/closed_loop.csv) | B2 is Triton W8; not V7/CUTLASS |
| C04 | TEXT C=8 throughput | 273.533 → 411.075 tok/s | same 09C2 protocol | [`closed_loop.csv`](../results/serving/closed_loop.csv) | fixed workload, not open-loop |
| C05 | Single-MLP M=192 peak | 1,870.643 → 532.838 µs (3.51×) | PACED single MLP, A8_SL candidate | [`shape_dispatch.csv`](../results/kernel/shape_dispatch.csv) | candidate peak, not final policy |
| C06 | B4 C=1 TEXT TPOT | 16.167 → 15.146 ms (6.31%) | 09C3 B2 vs B4 | [`closed_loop.csv`](../results/serving/closed_loop.csv) | not a concurrent-throughput claim |
| C07 | B2 high-load window goodput | 4.50 / 4.20 req/s | Final Auto 9 offered req/s, two rounds | [`final_fixed_concurrency.csv`](../results/serving/final_fixed_concurrency.csv) | 20 s windows |
| C08 | B4 high-load window goodput | 2.45 / 2.60 req/s | same 9 req/s protocol | [`final_fixed_concurrency.csv`](../results/serving/final_fixed_concurrency.csv) | not a general backend ranking |
| C09 | B5 high-load window goodput | 2.75 / 2.45 req/s | same 9 req/s protocol | [`final_fixed_concurrency.csv`](../results/serving/final_fixed_concurrency.csv) | not a general backend ranking |
| C10 | 09C1 quality screen | 256 predictions | 64 frozen ChartQA cases × 4 arms | [`quality/arm_scores.csv`](../results/quality/arm_scores.csv) | cohort screen |
| C11 | Final Auto quality screen | 384 predictions | 6 arms × 64 cases | [`quality/arm_scores.csv`](../results/quality/arm_scores.csv) | repeated fixed cases |
| C12 | Current Final Auto ledger | 24/24 PASS | controller report-level | [`run_ledgers.json`](../results/serving/run_ledgers.json) | current batch only |
| C13 | Fixed-concurrency requests | 588 | 12 formal phases | [`final_fixed_concurrency.csv`](../results/serving/final_fixed_concurrency.csv) | protocol count |
| C14 | Open-loop offered requests | 1,920 | 6 jobs × (40+100+180) | [`open_loop_inputs.csv`](../results/serving/open_loop_inputs.csv) | offered, not all successful |
| C15 | JOINT-02 J0→J1 goodput | 0.20 → 1.5875 req/s (7.94×) | 2×40 s windows, BF16/Dynamic, 8192/native | [`joint02.csv`](../results/serving/joint02.csv) | independent trace/SLO protocol |
| C16 | Final Auto 9 req/s mean | B2 4.350; B4 2.525; B5 2.600 req/s | current, two 20 s rounds | [`final_pressure_9rps.csv`](../results/serving/final_pressure_9rps.csv) | descriptive; clock caveat |

The C15 J0→J1 ratio is not the same as the resume's J7 8.06× statement:
J0→J1 holds budget and admission fixed; J7 changes both. Do not mix them.

## LM Head (separate legacy probe)

| ID | Claim | Values | Evidence | Limit |
|---|---|---|---|---|
| C17 | BF16 vs vec4 LM Head GEMV | 2.2446 → 1.0396 ms; 2.159× | [`final_bench_results.summary.json`](../results/lm_head/final_bench_results.summary.json) | synthetic activation; single kernel |
| C18 | Global-load instruction count | 39,047,552 → 9,875,840; 74.7% | [`ncu_key_metrics.json`](../results/lm_head/ncu_key_metrics.json) | instruction count, not bytes; NCU context |

C17 and C18 are **not** part of C01–C16. The v8.0 resume's main MLP serving
table does not include the LM Head probe. See
[`lm_head_kernel.md`](lm_head_kernel.md).

## Current versus unlocked batch

C12–C16 describe the current Final Auto v1 batch. The private archive's
`kernel01_final_auto_unlocked` directory has:

- 11 PASS + 1 RUNNING + 12 NOT_RUN at report level;
- raw directories for 11 hardware/CPU jobs;
- no quality or pressure jobs.

It is not a 24/24 run and not a 48/48 acceptance. The two-batch plan capacity
is 48, but only the current batch is complete.

## How to read the CSV

`results/claims_evidence.csv` fields:

- `claim_id` — stable public identifier;
- `experiment` — historical experiment label;
- `original_paths` / `original_sha256` — private archive paths and hashes;
- `baseline` / `candidate` — compared arms;
- `workload`, `concurrency`, `input_output_tokens`, `hardware`;
- `statistic` / `formula` / `value`;
- `supported_claim` / `excluded_claim`.

The audit checks that every listed original path/hash exists in
`results/evidence_manifest.json` and, when `--raw-archive` is supplied, in the
private archive.

## Claims intentionally not made

- Full-model INT8 or lossless quantization.
- 4.83× request concurrency.
- LM Head 2.159× as an end-to-end speedup.
- 1,918 full ChartQA questions; only 64 frozen cases.
- 48 tasks all PASS; current is 24/24 and unlocked is 11/24.
- Multi-GPU/NCCL/RDMA results.
- Production capacity or long-term SLO certification.
