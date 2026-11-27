# Selective INT8 MLP residency

## What is quantized

The language model has 36 layers. Each layer contributes:

- fused Gate/Up: `[24576, 4096]` = 100,663,296 elements
- Down: `[4096, 12288]` = 50,331,648 elements

Across 36 layers:

```text
elements = 36 × (24576×4096 + 4096×12288)
         = 5,435,817,984
```

The target is the **language MLP only**. Attention, the vision tower, and the
LM head remain in their original BF16 path. This is selective residency, not
full-model quantization.

## Weight quantization

For each output row `j`:

```text
s_w[j] = max(amax(|W[j,:]|), 1e-8) / 127
q_w[j,k] = clip(round(W[j,k] / s_w[j]), -127, 127)
```

The scale is FP32 and per output channel. The quantizer processes 128 output
rows at a time to avoid materializing a full FP32 copy of a `[24576,4096]`
matrix. The buffers are registered as non-persistent so a checkpoint reload
does not silently treat them as trained parameters.

## Activation paths

### M = 1: W8A16

The activation stays BF16. The W8A16 decode path (Triton for B2; CUDA V7 for
B4/B5) reads BF16 activation and INT8 weights, accumulates in **FP32**,
multiplies by the weight scale after the reduction, rounds to BF16, and then
applies the original SiLU×Up boundary. This avoids a second activation
quantize/dequantize step at decode. It is not an INT32-accumulator path.

### M > 1: W8A8

Each token computes:

```text
s_x[m] = max(amax(|X[m,:]|), 1e-8) / 127
I[m,j] = Σ_k q_x[m,k] · q_w[j,k]        # INT32 accumulation
Y[m,j] = BF16(I[m,j] · s_x[m] · s_w[j])
```

The Triton and CUTLASS paths both produce an INT32 result before the FP32
epilogue. `K=4096` and `K=12288` are checked against the INT32 upper bound in
the archived arithmetic; the software does not rely on saturation as a silent
correctness mechanism.

## Residency and release

The vLLM post-load hook:

1. calls the original `process_weights_after_loading`;
2. selects a language-MLP projection by layer prefix and exact shape;
3. allocates INT8 weights and FP32 scales;
4. registers non-persistent buffers;
5. optionally replaces the BF16 parameter with a meta tensor and releases the
   original storage.

The meta replacement is deliberately guarded. Once the BF16 storage is gone,
an unsupported input must fail closed, not fall back to reading a meta tensor.
The historical pilot used `BOTH` path checks plus execution-path audits. See
[`runtime_integration.md`](runtime_integration.md).

## Memory accounting

Approximate storage for the target projections:

| Item | Bytes / GiB |
|---|---:|
| 5,435,817,984 BF16 elements | 10.125 GiB |
| INT8 weights | 5.0625 GiB |
| 36 × (24576 + 4096) FP32 scales | 4,128,768 B |
| INT8 + scales | 5.0664 GiB |
| Net saved weight storage | **5.0587 GiB** |

The observed startup model-loading memory was 16.65 → 11.59 GiB, a 5.06 GiB
drop and a 30.4% reduction. This is **model-loading memory**, not peak process
memory and not an arbitrary-configuration capacity guarantee.

## KV capacity

For the historical configuration:

```text
bytes/token = 2 × 36 layers × 8 KV heads × 128 head_dim × 2 bytes
            = 147,456 B/token
```

At the same 85% memory budget in 09C2, the startup KV capacity changed from
9,600 to 46,400 (round 1) / 46,384 (round 2), a 4.83× capacity ratio. This is
a token-capacity ratio. It is not a 4.83× concurrency ratio: block
granularity, `max_num_seqs`, sequence lengths, and scheduler behavior still
limit concurrency.

## Source and evidence

- [`integration/vllm/dynamic/mlp_w8_pilot/__init__.py`](../integration/vllm/dynamic/mlp_w8_pilot/__init__.py)
- [`integration/vllm/hybrid/w8a8_common.py`](../integration/vllm/hybrid/w8a8_common.py)
- [`results/serving/runtime_memory.csv`](../results/serving/runtime_memory.csv)
- [`results/claims_evidence.csv`](../results/claims_evidence.csv)
- [`docs/claims_and_evidence.md`](claims_and_evidence.md)

## Limits

- No full-model INT8 and no lossless claim.
- The observed memory delta includes vLLM's allocator behavior; it is not a
  pure weight-byte calculation.
- The 4.83× KV ratio is specific to the 09C2 configuration.
- The 3.42× KV ratio from the JOINT-02 8192-context protocol is a different
  protocol and is not combined with 4.83×.
