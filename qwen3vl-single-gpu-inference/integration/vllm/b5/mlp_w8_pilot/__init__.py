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
    perf_lab = Path(os.environ["PERF_ROOT"]).resolve()

    # Keep the selected Hybrid overlay at higher priority.
    # Legacy kernel modules remain available through PERF_ROOT.

    if str(perf_lab) not in sys.path:
        sys.path.append(str(perf_lab))

    overlay_root = str(
        Path(__file__).resolve().parents[1]
    )

    sys.path[:] = [
        entry for entry in sys.path
        if entry != overlay_root
    ]

    sys.path.insert(0, overlay_root)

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

        if os.getenv("MLP_W8_HYBRID") == "1":
            if not re.search(
                r"(?:^|\.)language_model"
                r"(?:\.model)?"
                r"\.layers\.\d+\.mlp\."
                r"(gate_up_proj|down_proj)$",
                prefix,
            ):
                return False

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

        seen = getattr(layer, "_w8_pilot_seen", None)
        if seen is None:
            seen = set()
            layer._w8_pilot_seen = seen

        # 审计独立于 EXECUTED 日志，不因预热而提前结束
        audit_done = getattr(
            layer, "_w8_pilot_audit_done", None
        )
        if audit_done is None:
            audit_done = set()
            layer._w8_pilot_audit_done = audit_done

        flag = perf_lab / "exp020_real_audit.flag"

        if (
            os.getenv("MLP_W8_TENSOR_AUDIT") == "1"
            and flag.is_file()
            and path not in audit_done
        ):
            with torch.no_grad():
                # 从整个 Token 维度均匀抽取最多16行
                count = min(m, 16)
                idx = torch.linspace(
                    0, m - 1,
                    steps=count,
                    device=x.device,
                ).round().long().unique()

                xi = x.index_select(0, idx)

                # W8 候选输出
                yw = result.index_select(
                    0, idx
                ).float()

                # 同一份真实激活的 BF16 原始输出
                yr = original_apply(
                    self, layer, xi, bias
                ).float()

                if yw.shape != yr.shape:
                    raise RuntimeError(
                        "Shadow tensor shape mismatch"
                    )

                if (
                    not torch.isfinite(yw).all().item()
                    or not torch.isfinite(yr).all().item()
                ):
                    raise RuntimeError(
                        "Non-finite tensor in audit"
                    )

                input_max = xi.float().abs().max().item()
                ref_norm = torch.linalg.vector_norm(
                    yr
                ).item()
                w8_norm = torch.linalg.vector_norm(
                    yw
                ).item()

                # 零输入 / 零参考不构成有效精度证据
                if input_max <= 1e-8 or ref_norm <= 1e-8:
                    print(
                        "[MLP-W8-AUDIT-SKIP]",
                        getattr(layer, "prefix", "?"),
                        path,
                        f"input_max={input_max:.8f}",
                        f"ref_norm={ref_norm:.8f}",
                        flush=True,
                    )
                else:
                    diff = (yw - yr).abs()
                    flat = diff.flatten()

                    rel_l2 = (
                        torch.linalg.vector_norm(yw - yr)
                        / torch.linalg.vector_norm(yr)
                    ).item()

                    cosine = (
                        torch.nn.functional.cosine_similarity(
                            yw.flatten().unsqueeze(0),
                            yr.flatten().unsqueeze(0),
                        ).item()
                    )

                    print(
                        "[MLP-W8-REAL-TENSOR-AUDIT]",
                        "layer=", getattr(
                            layer, "prefix", "?"
                        ),
                        "path=", path,
                        "shape=", tuple(yw.shape),
                        "input_absmax=", f"{input_max:.8f}",
                        "reference_norm=", f"{ref_norm:.8f}",
                        "w8_norm=", f"{w8_norm:.8f}",
                        "rel_l2=", f"{rel_l2:.8f}",
                        "max_abs=", f"{flat.max().item():.8f}",
                        "p99_abs=", f"{torch.quantile(flat, 0.99).item():.8f}",
                        "mean_abs=", f"{flat.mean().item():.8f}",
                        "cosine=", f"{cosine:.8f}",
                        flush=True,
                    )

                    audit_done.add(path)

        if path not in seen:
            print(
                "[MLP-W8-PILOT] EXECUTED",
                path, layer.prefix,
                f"M={m}",
                flush=True,
            )
            seen.add(path)

        return result

    cls.process_weights_after_loading = post
    cls.apply = apply
    cls._w8_pilot_installed = True

    print(
        "[MLP-W8-PILOT] REGISTERED",
        flush=True,
    )


# KERNEL01-09A1 hybrid overlay.
# Existing entry point remains mlp_w8_pilot:register.

_legacy_register = register


def register():

    import os

    if os.getenv("MLP_W8_HYBRID") != "1":

        return _legacy_register()

    if os.getenv("MLP_W8_PATH_POLICY", "BOTH") != "BOTH":

        raise RuntimeError(
            "Hybrid requires MLP_W8_PATH_POLICY=BOTH"
        )

    if os.getenv("MLP_W8_TENSOR_AUDIT") == "1":

        raise RuntimeError(
            "Legacy shadow audit is not supported "
            "by this hybrid pilot"
        )

    result = _legacy_register()

    from vllm.model_executor.layers.linear import (
        UnquantizedLinearMethod,
    )

    if not getattr(
        UnquantizedLinearMethod,
        "_w8_pilot_installed",
        False,
    ):

        raise RuntimeError(
            "Legacy W8 hook was not enabled. "
            "Inspect original register() environment guards."
        )

    from hybrid_adapter import install_forward

    install_forward()

    if os.getenv("MLP_W8_HYBRID_GRAPH_AUDIT") == "1":

        from graph_audit import install

        install()

    import hashlib
    import sys
    from pathlib import Path

    plugin_path = Path(__file__).resolve()

    expected_path = (
        Path(os.environ["HYBRID_ROOT"])
        / "mlp_w8_pilot"
        / "__init__.py"
    ).resolve()

    assert plugin_path == expected_path, (
        plugin_path, expected_path
    )

    digest = hashlib.sha256(
        plugin_path.read_bytes()
    ).hexdigest()

    assert digest == os.environ["HYBRID_PLUGIN_SHA256"]

    print(
        f"[HYBRID-REGISTER] "
        f"pid={os.getpid()} "
        f"sha256={digest} "
        f"path={plugin_path}",
        flush=True,
    )

    return result

