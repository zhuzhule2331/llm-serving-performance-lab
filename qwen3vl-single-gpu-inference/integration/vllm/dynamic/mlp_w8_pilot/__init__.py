import os
import re
import sys
from pathlib import Path

def register():
    print('[E5K-RUNTIME] VERSION=DYNAMIC PID=' + str(os.getpid()) + ' PATH=' + str(Path(__file__).resolve()), flush=True)
    if os.getenv("MLP_W8_PILOT") != "1":
        return

    import torch
    import triton
    from vllm.model_executor.layers.linear import (
        UnquantizedLinearMethod,
    )

    cls = UnquantizedLinearMethod

    if getattr(cls, "_w8_pilot_installed", False):
        return

    # 导入已有的、经过 EXP-015～019 测试的 Kernel
    perf_lab = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(perf_lab))

    from exp015_dual_path import w8_decode
    from exp017_w8a8_prefill import quantize_activations
    from .e5j_generated_kernels import w8a8_matmul_dynamic

    original_post = cls.process_weights_after_loading
    original_apply = cls.apply

    shapes = {
        "gate_up_proj": (24576, 4096),
        "down_proj": (4096, 12288),
    }

    def selected(layer):
        prefix = str(getattr(layer, "prefix", ""))

        match = re.search(
            r"(?:^|\.)layers\.(\d+)\.mlp\."
            r"(gate_up_proj|down_proj)$",
            prefix,
        )

        if match is None:
            return False

        target = os.getenv("MLP_W8_LAYER_IDS", "0")

        if target != "all":
            allowed = {
                int(v)
                for v in target.split(",")
                if v.strip()
            }

            if int(match.group(1)) not in allowed:
                return False

        return (
            tuple(layer.weight.shape)
            == shapes[match.group(2)]
        )

    def post(self, layer):
        result = original_post(self, layer)

        if not selected(layer):
            return result

        w = layer.weight.detach()

        if w.device.type != "cuda":
            print(
                "[MLP-W8-PILOT] target weight is not CUDA",
                layer.prefix,
                flush=True,
            )
            return result

        # 分块量化，避免整层 FP32 临时副本
        n, k = w.shape
        q = torch.empty(
            (n, k), device=w.device, dtype=torch.int8
        )
        s = torch.empty(
            (n,), device=w.device, dtype=torch.float32
        )

        with torch.no_grad():
            for start in range(0, n, 128):
                end = min(start + 128, n)
                block = w[start:end].float()

                scale = (
                    block.abs().amax(dim=1)
                    .clamp_min(1e-8) / 127.0
                )

                q[start:end].copy_(
                    torch.round(block / scale[:, None])
                    .clamp(-127, 127)
                    .to(torch.int8)
                )
                s[start:end].copy_(scale)

        layer.register_buffer(
            "_w8_pilot_q", q, persistent=False
        )
        layer.register_buffer(
            "_w8_pilot_s", s, persistent=False
        )

        print(
            "[MLP-W8-PILOT] QUANTIZED",
            layer.prefix, tuple(q.shape),
            flush=True,
        )

        if os.getenv("MLP_W8_SINGLE_RESIDENT") == "1":
            # 实验性实现：保留 Parameter 形状，
            # 但不再保留原始 BF16 GPU 存储。
            import gc

            original_dtype = layer.weight.dtype

            layer.weight = torch.nn.Parameter(
                torch.empty(
                    (n, k),
                    device="meta",
                    dtype=original_dtype,
                ),
                requires_grad=False,
            )

            del w
            gc.collect()

            print(
                "[MLP-W8-SINGLE] RELEASED",
                layer.prefix,
                "GPU_BF16_REPLACED_WITH_META",
                flush=True,
            )

        return result

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "_w8_pilot_q"):
            return original_apply(self, layer, x, bias)

        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.device.type != "cuda"
            or bias is not None
        ):
            raise RuntimeError(
                "MLP-W8-PILOT unsupported input: "
                f"shape={tuple(x.shape)}, "
                f"dtype={x.dtype}, bias={bias is not None}"
            )

        m, k = x.shape

        policy = os.getenv("MLP_W8_PATH_POLICY", "BOTH")
        if policy not in ("BOTH", "PREFILL_ONLY", "DECODE_ONLY"):
            raise RuntimeError(f"Unknown MLP_W8_PATH_POLICY: {policy}")

        # 在当前单请求、max_num_seqs=1 条件下按 Token 数分派。
        # m==1 不等价于所有调度场景下的 Decode。
        if policy == "PREFILL_ONLY" and m == 1:
            return original_apply(self, layer, x, bias)

        if policy == "DECODE_ONLY" and m > 1:
            return original_apply(self, layer, x, bias)

        q = layer._w8_pilot_q
        s = layer._w8_pilot_s
        n = q.shape[0]

        x = x.contiguous()

        # Decode: BF16 activation, INT8 weight
        if m == 1:
            out = torch.empty(
                (n,),
                device=x.device,
                dtype=torch.bfloat16,
            )

            w8_decode[(triton.cdiv(n, 4),)](
                x, q, s, out,
                n, k, 4, 1024,
                num_warps=4,
            )

            result = out.view(1, n)
            path = "W8A16_DECODE"

        # Prefill / batched GEMM
        else:
            xq = torch.empty(
                (m, k),
                device=x.device,
                dtype=torch.int8,
            )
            xs = torch.empty(
                (m,),
                device=x.device,
                dtype=torch.float32,
            )
            result = torch.empty(
                (m, n),
                device=x.device,
                dtype=torch.bfloat16,
            )

            quantize_activations[(m,)](
                x, xq, xs,
                k, triton.next_power_of_2(k),
                num_warps=8 if k > 4096 else 4,
            )

            w8a8_matmul_dynamic[(
                triton.cdiv(m, 64)
                * triton.cdiv(n, 128),
            )](
                xq, xs, q, s, result,
                m, n, k,
                64, 128, 128, 4,
                num_warps=4,
                num_stages=3,
            )

            path = "W8A8_PREFILL"

        return result

    cls.process_weights_after_loading = post
    cls.apply = apply
    cls._w8_pilot_installed = True

    print(
        "[MLP-W8-PILOT] REGISTERED",
        flush=True,
    )
