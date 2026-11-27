# LM Head benchmark (legacy, optional)

`final_bench.py` is the historical driver for the separate INT8 LM Head
probe. It requires:

- an authorized `lm_head_int8_rowwise.safetensors` artifact with `weight_q`
  `[151936,4096]` INT8 and `scales` FP32;
- PyTorch with CUDA and `torch.utils.cpp_extension`;
- optionally, an authorized BF16 LM Head shard and a captured hidden vector.

The source intentionally refuses to run unless `CUDA_VISIBLE_DEVICES=0` and a
3090 is visible. It builds `ncu_int8_probe.cpp` + `ncu_int8_probe.cu` into a
JIT extension, checks V2 vs vec4 on eight activation vectors, then runs the
12-round heater-matched benchmark.

Do not run this against a shared GPU without exclusive access. Do not treat
the resulting `2.159×` as an end-to-end result. See
[`docs/lm_head_kernel.md`](../../docs/lm_head_kernel.md).

`run_final.sh` is a sanitized wrapper added during packaging; the historical
script contained server-local default paths.

The original full archive is not distributed. The sanitized aggregate result
is in [`results/lm_head/`](../../results/lm_head/).
