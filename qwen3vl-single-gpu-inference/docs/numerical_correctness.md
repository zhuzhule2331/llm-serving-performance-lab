# Numerical correctness and quality screens

## Three layers, three different claims

| Layer | Question | Evidence | Not evidence of |
|---|---|---|---|
| Tensor | Does the kernel implement the stated integer/float math? | INT32 reference, FP32 dequantization, BF16 rounding, alignment/shape cases | model quality |
| Activation/logits | Does error stay within an explainable boundary through the MLP? | intermediate vectors, logits/top-k, strict activation separation | full-model bitwise equality |
| Task | Does output quality regress on a frozen screen? | 64 ChartQA cases, paired discordance, exact McNemar | population non-inferiority |

## Tensor-level checks

The archived CUTLASS/MLP validation includes:

- exact CPU INT64/INT32 reference for small shapes;
- sampled plus boundary indices for larger shapes;
- random, signed, negative, and zero-row inputs;
- multiple M/N/K shapes, including non-tile-aligned shapes;
- eager versus Graph replay equality;
- separate INT32 accumulation and FP32 dequantization checks.

Two historical batches record:

```text
05F-FIX: 144 checks, 168,247,296 elements
08A:     138 checks, 127,696,896 elements
```

These element counts are protocol totals, not independent samples. The same
shape can appear in multiple protocols. A local GPU rerun is **NOT_TESTED**.

## Activation and logits

The 08C investigation separated:

1. Gate projection;
2. the BF16 SiLU×Up activation;
3. activation quantization;
4. the scale epilogue;
5. the Down projection.

The finding was that a compiler-fused activation could change a BF16 rounding
boundary while the integer dot product remained intact. `strict_swiglu`
preserves the original eager operation order:

```python
gate = gu[:, :I]
up = gu[:, I:]
silu = F.silu(gate)      # materialize BF16 first
return silu * up         # then multiply
```

The custom-op fake implementation only derives metadata; it does not inspect
data pointers and is not a numerical check. The claim is **activation
rounding isolation**, not “the compiler is broken” and not “the entire model
is bitwise identical.”

## Task-level frozen ChartQA

The fixed set contains 64 cases. The input manifest originally filtered
1,918 candidate questions; the formal evaluation is the frozen 64, not 1,918
full questions. Exact scoring applies NFKC, casefold, and whitespace
normalization. Relaxed scoring parses numeric/percent answers with a 5%
relative tolerance; truncation and zero handling are defined in the scoring
code.

Observed aggregate exact/relaxed results:

| Batch | Exact | Relaxed |
|---|---:|---:|
| 09C1 Q0 | 42/64 | 46/64 |
| 09C1 Q1 | 43/64 | 48/64 |
| 09C1 Q2 | 41/64 | 46/64 |
| 09C1 Q3 | 41/64 | 47/64 |
| Final Auto B2 C1 / C4 | 41/64 each | 45/64 each |
| Final Auto B4 C1 / C4 | 42/64 each | 47/64 each |
| Final Auto B5 C1 / C4 | 42/64, 40/64 | 47/64, 46/64 |

The table in [`results/quality/arm_scores.csv`](../results/quality/arm_scores.csv)
stores exact/relaxed counts with 64 predictions per arm. Paired comparisons
use identical case/image/gold payloads. The B5 C1→C4 exact result loses two
cases; the archived review retains this as a regression-risk signal rather
than hiding it behind the controller PASS.

## LM Head probe

The separate INT8 LM Head probe reports:

```text
8 activation vectors
max_abs = 4.470348358154297e-08
max_relative_l2 = 9.490062780059816e-08
top1_all = true
```

This validates the vec4 kernel against V2 on the probed vectors. It does not
validate the full model or prove serving quality. See
[`lm_head_kernel.md`](lm_head_kernel.md).

## What the audit does locally

The CPU release audit checks:

- CSV/JSON schema and arithmetic;
- 588 fixed-concurrency rows and 1,920 open-loop rows;
- 256 + 384 quality predictions and paired discordance;
- McNemar arithmetic;
- source/evidence hashes;
- no sensitive paths/tokens in release text.

It does not import torch, Triton, or vLLM and does not execute CUDA. A CPU
test pass is not a substitute for a GPU numerical run.

## Limits

- 64 ChartQA cases are a screen; confidence intervals/power are not
  established.
- The LM Head probe uses a synthetic BF16-rounded activation.
- Not every layer/shape was checked bitwise.
- The 2.159× LM Head and 3.51× A8_SL results are separate from the main MLP
  serving result.
