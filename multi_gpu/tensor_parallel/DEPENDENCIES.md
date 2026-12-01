# TP2 W8 Dependencies

The historical TP2 W8 overlay does not reimplement the single-GPU kernels. It imports
the already-tested single-GPU modules at runtime. Those modules are **not duplicated**
under `multi_gpu/`; the repository includes them at their original paths.

| Import | Public path | Public SHA256 |
|---|---|---|
| `exp015_dual_path.w8_decode` | `qwen3vl-single-gpu-inference/quantization/exp015_dual_path.py` | `779c504cc659fb92add667e471a3decbc2d99dd24a49ac7dc6e0e472204d5a7e` |
| `exp017_w8a8_prefill.quantize_activations` | `qwen3vl-single-gpu-inference/quantization/exp017_w8a8_prefill.py` | `322367726b4d0459d38a0f97bb4591b0b3b7e9a006ff88b233a74e2de508b770` |
| TP2 overlay plugin | `multi_gpu/tensor_parallel/overlay/mlp_w8_pilot/__init__.py` | `8efa2e59c52bc681456a730da27b732da4a35644ed6f6ba65a6390cfe6359727` |
| Generated Triton W8A8 kernel | `multi_gpu/tensor_parallel/overlay/mlp_w8_pilot/e5j_generated_kernels.py` | `377bccad52bc6058cf8fbbc8e4f7bd256931f50e53705cedaedbaf31eedfdab8` |

The overlay is the actual R7 adapter from the final archive. It selects only the
`gate_up_proj` and `down_proj` projections at local shapes `[12288, 4096]` and
`[4096, 6144]`, uses W8A16 at M=1, W8A8 at M>1, and leaves the outer row-parallel
AllReduce outside the quantized MLP.

## Environment contract

The historical launch set the following variables. This list is descriptive; it is not
a production configuration.

| Variable | Historical role |
|---|---|
| `MLP_W8_PILOT=1` | enables the overlay |
| `E5L_ROOT` | directory containing `exp015_dual_path.py` and `exp017_w8a8_prefill.py` |
| `E5L_PLUGIN_FILE` | path to the overlay `mlp_w8_pilot/__init__.py` |
| `E5L_EXPECTED_SHA256` | expected overlay plugin hash |
| `MG04_TP_W8_KERNEL_SHA256` | expected generated-kernel hash |
| `MLP_W8_LAYER_IDS=all` | select all 36 layers |
| `MLP_W8_SINGLE_RESIDENT=1` | keep the single-resident release policy |
| `MLP_W8_PATH_POLICY=BOTH` | select both Gate-Up and Down |
| `E5L_EXPECTED_VARIANT=DYNAMIC` | expected dynamic W8 path |
| `E5K_EXPECTED_VARIANT=DYNAMIC` | expected runtime variant |
| `E5L_ENFORCE=1` | enforce hash/variant checks |
| `PYTHONPATH` | must include the overlay directory; the historical launch also included the E5 root |
| `VLLM_PLUGINS=mlp_w8_pilot` | vLLM plugin registration |
| `VLLM_USE_V2_MODEL_RUNNER=1` | historical vLLM runner mode |

The public overlay `sitecustomize.py` verifies both hashes and calls `os._exit(78)` on a
mismatch. **Do not add it to a global `PYTHONPATH`**, a login shell, or a general
Python environment. It is a narrow historical launch hook, not a general-purpose
site customization.

## CPU-only preflight

`check_env.py` is new public tooling. It checks the dependency paths, hashes and the
environment without importing torch, vLLM or Triton.

```bash
cd multi_gpu
python tensor_parallel/check_env.py --json
```

It reports `FAIL` when files or variables are missing. A `PASS` means only that the
configuration is internally consistent; it is **not** a GPU test, does not load the
model, and does not prove the historical kernel executed.
