import json
import re
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.testing
from huggingface_hub import snapshot_download
from safetensors import safe_open

from exp015_dual_path import w8_decode, H, I

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
LAYER = 0
ROOT = Path(__file__).resolve().parent
OUT = ROOT / (
    "exp016_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)


@triton.jit
def w8_prefill(
    X, WQ, S, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    G: tl.constexpr,
):
    pid = tl.program_id(0)

    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)

    width = G * nn
    gid = pid // width
    first_m = gid * G
    actual_m = tl.minimum(nm - first_m, G)

    pm = first_m + (pid % width) % actual_m
    pn = (pid % width) // actual_m

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    scales = tl.load(
        S + rn, mask=rn < N, other=0
    )

    acc = tl.zeros((BM, BN), tl.float32)

    for step in range(tl.cdiv(K, BK)):
        k = step * BK + rk

        a = tl.load(
            X + rm[:, None] * K + k[None, :],
            mask=(rm[:, None] < M) & (k[None, :] < K),
            other=0,
        )

        q = tl.load(
            WQ + rn[None, :] * K + k[:, None],
            mask=(rn[None, :] < N) & (k[:, None] < K),
            other=0,
        )

        # INT8 权重在 Tile 内反量化成 BF16
        # 然后通过 tl.dot 使用 Tensor Core
        b = (
            q.to(tl.float32) * scales[None, :]
        ).to(tl.bfloat16)

        acc = tl.dot(a, b, acc)

    tl.store(
        Y + rm[:, None] * N + rn[None, :],
        acc.to(tl.bfloat16),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


def bench(fn):
    return float(
        triton.testing.do_bench(
            fn, warmup=20, rep=60
        )
    )


def rel_l2(a, b):
    return float(
        (
            (a.float() - b.float()).norm()
            / b.float().norm().clamp_min(1e-12)
        ).item()
    )


def find_checkpoint():
    return Path(
        snapshot_download(
            repo_id=MODEL,
            local_files_only=True,
        )
    )


def load_weights(folder):
    index = folder / "model.safetensors.index.json"

    if index.is_file():
        weight_map = json.loads(
            index.read_text(encoding="utf-8")
        )["weight_map"]
    else:
        weight_map = {}

        for shard in sorted(folder.glob("*.safetensors")):
            with safe_open(
                str(shard), framework="pt", device="cpu"
            ) as handle:
                for key in handle.keys():
                    weight_map[key] = shard.name

    result = {}

    for part in ("gate", "up", "down"):
        suffix = f".layers.{LAYER}.mlp.{part}_proj.weight"

        matches = [
            key for key in weight_map
            if key.endswith(suffix)
        ]

        if len(matches) != 1:
            raise RuntimeError(
                f"Cannot uniquely locate {suffix}: {matches}"
            )

        key = matches[0]
        shard = folder / weight_map[key]

        print(f"[LOAD] {key}", flush=True)

        with safe_open(
            str(shard), framework="pt", device="cpu"
        ) as handle:
            result[part] = handle.get_tensor(key)

    return result


def quantize(weight):
    # 对输出通道进行对称 INT8 量化
    wf = weight.float()

    scales = (
        wf.abs().amax(dim=1)
        .clamp_min(1e-8) / 127.0
    )

    q = (
        torch.round(wf / scales[:, None])
        .clamp(-127, 127)
        .to(torch.int8)
    )

    del wf
    return q.contiguous(), scales.contiguous()


def decode_kernel(x, q, s, out):
    n, k = q.shape

    w8_decode[(triton.cdiv(n, 4),)](
        x, q, s, out,
        n, k, 4, 1024,
        num_warps=4,
    )


def run_decode(gate_up, down, qgu, sgu, qd, sd):
    print("\n===== REAL-WEIGHT DECODE =====", flush=True)

    errors = []
    kernel_checks = []

    for seed in range(8):
        torch.manual_seed(2026 + seed)

        x = torch.randn(
            H, device="cuda", dtype=torch.bfloat16
        )

        bf_gu = torch.mm(
            x[None, :], gate_up.T
        )[0]

        q_gu = torch.empty_like(bf_gu)
        decode_kernel(x, qgu, sgu, q_gu)

        # 验证 Kernel 对量化权重的计算是否正确
        # 与量化前模型误差分开考察
        w_ref = (
            qgu[:128].float() * sgu[:128, None]
        )

        mathematical_ref = (
            x.float() @ w_ref.T
        )

        kernel_checks.append(
            rel_l2(q_gu[:128], mathematical_ref)
        )

        bf_act = (
            F.silu(bf_gu[:I]) * bf_gu[I:]
        ).contiguous()

        q_act = (
            F.silu(q_gu[:I]) * q_gu[I:]
        ).contiguous()

        bf_down = torch.mm(
            bf_act[None, :], down.T
        )[0]

        q_down = torch.empty_like(bf_down)
        decode_kernel(q_act, qd, sd, q_down)

        errors.append({
            "seed": seed,
            "gateup_relative_l2": rel_l2(
                q_gu, bf_gu
            ),
            "full_mlp_relative_l2": rel_l2(
                q_down, bf_down
            ),
        })

    torch.cuda.synchronize()

    assert max(kernel_checks) < 0.01, (
        "W8 Decode kernel does not match quantized math"
    )

    x = torch.randn(
        H, device="cuda", dtype=torch.bfloat16
    )

    result = {
        "correctness": errors,
        "kernel_quantized_reference_max_rel_l2": max(
            kernel_checks
        ),
        "performance": {},
    }

    for name, w, q, s in [
        ("gateup", gate_up, qgu, sgu),
        ("down", down, qd, sd),
    ]:
        k = w.shape[1]
        input_x = (
            x if k == H else torch.randn(
                k, device="cuda", dtype=torch.bfloat16
            )
        )

        bf_out = torch.empty(
            1, w.shape[0],
            device="cuda",
            dtype=torch.bfloat16,
        )

        q_out = torch.empty(
            w.shape[0],
            device="cuda",
            dtype=torch.bfloat16,
        )

        def bf():
            torch.mm(
                input_x[None, :], w.T, out=bf_out
            )

        def int8():
            decode_kernel(input_x, q, s, q_out)

        bf()
        int8()
        torch.cuda.synchronize()

        bf_ms = bench(bf)
        int8_ms = bench(int8)

        result["performance"][name] = {
            "bf16_ms": bf_ms,
            "int8_ms": int8_ms,
            "speedup": bf_ms / int8_ms,
        }

        print(
            f"{name}: BF16={bf_ms:.4f}ms "
            f"W8={int8_ms:.4f}ms "
            f"speedup={bf_ms/int8_ms:.3f}x",
            flush=True,
        )

    print(
        "Full MLP relative L2 errors:",
        [round(v["full_mlp_relative_l2"], 5)
         for v in errors],
        flush=True,
    )

    return result


def run_prefill(gate_up, qgu, sgu):
    print("\n===== REAL-WEIGHT PREFILL =====", flush=True)

    result = {}

    for m in (128, 2048, 1811):
        x = torch.randn(
            m, H, device="cuda", dtype=torch.bfloat16
        )

        bf_out = torch.empty(
            m, 2 * I,
            device="cuda",
            dtype=torch.bfloat16,
        )

        q_out = torch.empty_like(bf_out)

        def bf():
            torch.mm(
                x, gate_up.T, out=bf_out
            )

        def int8():
            w8_prefill[(
                triton.cdiv(m, 64)
                * triton.cdiv(2 * I, 128),
            )](
                x, qgu, sgu, q_out,
                m, 2 * I, H,
                64, 128, 64, 4,
                num_warps=4,
                num_stages=3,
            )

        bf()
        int8()
        torch.cuda.synchronize()

        # 用量化权重对应的数学参考检查 Kernel
        ref_sample = (
            x[:8].float()
            @ (
                qgu[:128].float()
                * sgu[:128, None]
            ).T
        )

        kernel_check = rel_l2(
            q_out[:8, :128], ref_sample
        )

        if kernel_check >= 0.02:
            raise RuntimeError(
                f"W8 prefill kernel mismatch M={m}: "
                f"{kernel_check}"
            )

        model_error = rel_l2(q_out, bf_out)

        bf_before = bench(bf)
        q_first = bench(int8)
        q_second = bench(int8)
        bf_after = bench(bf)

        bf_ms = (bf_before + bf_after) / 2
        int8_ms = (q_first + q_second) / 2

        result[str(m)] = {
            "bf16_ms": bf_ms,
            "w8_ms": int8_ms,
            "speedup": bf_ms / int8_ms,
            "relative_l2_vs_bf16": model_error,
            "kernel_quantized_reference_rel_l2": kernel_check,
            "bf16_before_ms": bf_before,
            "bf16_after_ms": bf_after,
        }

        print(
            f"M={m} "
            f"BF16={bf_ms:.4f}ms "
            f"W8={int8_ms:.4f}ms "
            f"speedup={bf_ms/int8_ms:.3f}x "
            f"relL2={model_error:.5f}",
            flush=True,
        )

    return result


def main():
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    torch.manual_seed(2026)

    OUT.mkdir(parents=True, exist_ok=False)

    free, total = torch.cuda.mem_get_info()

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        f"Free GPU memory: {free/2**30:.2f} GiB"
    )

    if free < 4 * 2**30:
        raise RuntimeError(
            "GPU 空闲显存不足 4 GiB，避免竞争"
        )

    folder = find_checkpoint()
    print("Checkpoint:", folder, flush=True)

    cpu_weights = load_weights(folder)

    gate = cpu_weights["gate"].to(
        "cuda", dtype=torch.bfloat16
    )
    up = cpu_weights["up"].to(
        "cuda", dtype=torch.bfloat16
    )
    down = cpu_weights["down"].to(
        "cuda", dtype=torch.bfloat16
    )

    gate_up = torch.cat((gate, up), dim=0)
    del gate, up, cpu_weights

    assert gate_up.shape == (2 * I, H)
    assert down.shape == (H, I)

    print("[QUANT] Real MLP weights", flush=True)

    qgu, sgu = quantize(gate_up)
    qd, sd = quantize(down)

    result = {
        "experiment": "EXP-016",
        "model": MODEL,
        "layer": LAYER,
        "checkpoint": str(folder),
        "activation_source": "synthetic BF16 inputs",
        "weight_source": "real checkpoint layer 0",
        "weight_scheme": "symmetric INT8 per output channel",
        "weight_memory": {
            "bf16_mlp_bytes": (
                gate_up.numel() + down.numel()
            ) * 2,
            "int8_mlp_bytes": (
                qgu.numel() + qd.numel()
                + sgu.numel() * sgu.element_size()
                + sd.numel() * sd.element_size()
            ),
        },
    }

    def save():
        (OUT / "results.json").write_text(
            json.dumps(
                result, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )

    save()

    try:
        result["decode"] = run_decode(
            gate_up, down, qgu, sgu, qd, sd
        )
    except Exception as e:
        result["decode_error"] = repr(e)
        print("[DECODE FAILED]", repr(e), flush=True)

    save()

    try:
        result["prefill"] = run_prefill(
            gate_up, qgu, sgu
        )
    except Exception as e:
        result["prefill_error"] = repr(e)
        print("[PREFILL FAILED]", repr(e), flush=True)

    save()

    print("\n========== EXP-016 COMPLETE ==========")
    print("Saved:", OUT / "results.json")


if __name__ == "__main__":
    main()
