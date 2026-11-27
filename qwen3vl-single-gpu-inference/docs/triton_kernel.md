# Triton W8A8 path

## Where it is used

The B2 path uses two Triton implementations:

- `w8_decode`: M=1, BF16 activation × INT8 weight, FP32 accumulation and
  weight-scale epilogue;
- `w8a8_matmul_static` / `w8a8_matmul_dynamic`: M>1, per-token activation
  quantization, INT8 × INT8 dot product, INT32 accumulation, FP32
  dequantization, BF16 store.

The generated dynamic kernel is
[`integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py`](../integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py).
The historical decode/activation kernels are in
[`quantization/exp015_dual_path.py`](../quantization/exp015_dual_path.py) and
[`quantization/exp017_w8a8_prefill.py`](../quantization/exp017_w8a8_prefill.py).

## Static vs dynamic M

The static kernel is straightforward:

```text
grid = ceil(M/BM) × ceil(N/BN)
pid -> group of GROUP_M M-tiles
rows = pm*BM + arange(BM)
cols = pn*BN + arange(BN)
acc = zeros(BM, BN, int32)
for k-tile:
    a = XQ[rows, k]
    w = WQ[cols, k]
    acc += dot(a, transpose(w), acc, out_dtype=int32)
y = acc.float() * sx[rows] * sw[cols] -> bfloat16
```

The dynamic kernel is the same math but takes `M` at runtime:

```python
@triton.jit(do_not_specialize=["M"])
def w8a8_matmul_dynamic(XQ, XS, WQ, WS, Y, M,
                        N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr,
                        BK: tl.constexpr, GROUP_M: tl.constexpr):
    ...
```

`N`, `K`, and tile constants remain compile-time. `M` appears as an `i32`
runtime argument in the TTIR. This avoids a new artifact for every new
token-row count, at the cost of a runtime shape calculation and masks.

## Grouped tiling

The B2 call uses `BM=64`, `BN=128`, `BK=128`, `GROUP_M=4`, `num_warps=4`,
and `num_stages=3` in the historical integration snapshot. The group
ordering keeps a small set of M tiles together so L2 reuse is less sensitive
to a single row of the output.

The kernel does not claim that this tile is universally optimal. The
`dispatch_candidates.json` and `shape_dispatch.csv` records multiple
Triton/CUTLASS candidates; the policy chooses a safer point than the raw
per-shape minimum.

## Numerical semantics

The dot product is integer:

```text
acc[m,n] = Σ_k qx[m,k] * qw[n,k]          # int32
out[m,n] = BF16(acc * sx[m] * sw[n])
```

The BF16 store is a deliberate rounding boundary. The archived debug work
found that an Inductor-fused activation could change the BF16 activation
rounding independently of the quantized dot product; `strict_swiglu` keeps
the original eager operation order in the hybrid path. See
[`numerical_correctness.md`](numerical_correctness.md).

## Why dynamic M helped first-request latency

Static M kernels can create new compile artifacts when an image/text sample
produces a previously unseen row count. The observed archive count was
18–20 static artifacts versus 2 dynamic artifacts; a new-image first E2E
measurement fell by about 65%, while warm measurements were roughly flat.
That is a compilation/caching effect, not a claim that every request saves
0.9 s.

## Source and evidence

- [`integration/vllm/dynamic/mlp_w8_pilot/__init__.py`](../integration/vllm/dynamic/mlp_w8_pilot/__init__.py)
- [`integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py`](../integration/vllm/dynamic/mlp_w8_pilot/e5j_generated_kernels.py)
- [`benchmarks/microbench/w8a8/benchmark_w8a8.py`](../benchmarks/microbench/w8a8/benchmark_w8a8.py)
- [`results/kernel/shape_dispatch.csv`](../results/kernel/shape_dispatch.csv)
- [`docs/claims_and_evidence.md`](claims_and_evidence.md)

## Limits

- The dynamic kernel still specializes N/K/tiles; it is not fully shape-free.
- The archive does not establish that every possible M is covered by an
  optimized path.
- The 18–20 → 2 artifact count and the −65% first-E2E observation are
  historical, not a local reproduction.
