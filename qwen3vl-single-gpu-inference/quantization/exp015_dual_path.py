import json
from datetime import datetime
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.testing
from transformers import AutoConfig

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
cfg = AutoConfig.from_pretrained(
    MODEL, local_files_only=True
).text_config

H = int(cfg.hidden_size)
I = int(cfg.intermediate_size)

OUT = Path(__file__).resolve().parent / (
    "exp015_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)


# ============================================================
# Decode: W8A16 Weight-only GEMV
# X: BF16 [K]
# W: INT8 [N,K]
# S: FP32 [N], per-output-row scale
# ============================================================

@triton.jit
def w8_decode(
    X, WQ, S, Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    kk = tl.arange(0, BK)

    partial = tl.zeros((BR, BK), tl.float32)

    for step in range(tl.cdiv(K, BK)):
        k = step * BK + kk

        q = tl.load(
            WQ + rows[:, None] * K + k[None, :],
            mask=(rows[:, None] < N) & (k[None, :] < K),
            other=0,
        ).to(tl.float32)

        x = tl.load(
            X + k,
            mask=k < K,
            other=0,
        ).to(tl.float32)

        partial += q * x[None, :]

    values = tl.sum(partial, 1)

    scales = tl.load(
        S + rows, mask=rows < N, other=0
    )

    tl.store(
        Y + rows,
        (values * scales).to(tl.bfloat16),
        mask=rows < N,
    )


# ============================================================
# Prefill baseline epilogue: fused SwiGLU
# P = [M, 2*I]
# ============================================================

@triton.jit
def silu_mul(
    P, Y,
    M: tl.constexpr,
    I: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    mask = idx < M * I

    row = idx // I
    col = idx % I

    gate = tl.load(
        P + row * (2 * I) + col,
        mask=mask, other=0,
    ).to(tl.float32)

    up = tl.load(
        P + row * (2 * I) + I + col,
        mask=mask, other=0,
    ).to(tl.float32)

    value = gate / (1.0 + tl.exp(-gate)) * up

    tl.store(
        Y + idx,
        value.to(tl.bfloat16),
        mask=mask,
    )


# ============================================================
# Prefill candidate: Gate + Up + SwiGLU 一体化
# W = [2*I, H]
# ============================================================

@triton.jit
def gateup_fused(
    X, W, Y,
    M: tl.constexpr,
    H: tl.constexpr,
    I: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    G: tl.constexpr,
):
    pid = tl.program_id(0)

    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(I, BN)

    group_width = G * num_n
    group_id = pid // group_width

    first_m = group_id * G
    group_m = tl.minimum(G, num_m - first_m)

    pm = first_m + (pid % group_width) % group_m
    pn = (pid % group_width) // group_m

    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)

    acc_gate = tl.zeros((BM, BN), tl.float32)
    acc_up = tl.zeros((BM, BN), tl.float32)

    for step in range(tl.cdiv(H, BK)):
        k = step * BK + kk

        a = tl.load(
            X + rows[:, None] * H + k[None, :],
            mask=(rows[:, None] < M) & (k[None, :] < H),
            other=0,
        )

        wg = tl.load(
            W + cols[None, :] * H + k[:, None],
            mask=(cols[None, :] < I) & (k[:, None] < H),
            other=0,
        )

        wu = tl.load(
            W + (I + cols[None, :]) * H + k[:, None],
            mask=(cols[None, :] < I) & (k[:, None] < H),
            other=0,
        )

        acc_gate = tl.dot(a, wg, acc_gate)
        acc_up = tl.dot(a, wu, acc_up)

    gate = acc_gate.to(tl.bfloat16).to(tl.float32)
    up = acc_up.to(tl.bfloat16).to(tl.float32)

    result = gate / (1.0 + tl.exp(-gate)) * up

    tl.store(
        Y + rows[:, None] * I + cols[None, :],
        result.to(tl.bfloat16),
        mask=(rows[:, None] < M) & (cols[None, :] < I),
    )


def bench(fn):
    return float(
        triton.testing.do_bench(fn, warmup=20, rep=60)
    )


def test_decode(name, n, k):
    print(
        f"\n[DECODE W8A16] {name} "
        f"W=[{n},{k}], M=1",
        flush=True,
    )

    w = torch.randn(
        (n, k), device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(
        (1, k), device="cuda", dtype=torch.bfloat16
    )
    ref = torch.empty(
        (1, n), device="cuda", dtype=torch.bfloat16
    )

    def baseline():
        torch.mm(x, w.T, out=ref)

    baseline()

    # 一次性量化，不计入逐 Token GEMV 延迟
    scales = (
        w.float().abs().amax(dim=1).clamp_min(1e-8) / 127.0
    )

    wq = (
        torch.round(w.float() / scales[:, None])
        .clamp(-127, 127)
        .to(torch.int8)
    )

    out = torch.empty(
        n, device="cuda", dtype=torch.bfloat16
    )

    def candidate():
        w8_decode[(triton.cdiv(n, 4),)](
            x, wq, scales, out,
            n, k, 4, 1024,
            num_warps=4,
        )

    candidate()
    torch.cuda.synchronize()

    relative_l2 = (
        (out.float() - ref[0].float()).norm()
        / ref.float().norm().clamp_min(1e-12)
    ).item()

    if relative_l2 >= 0.03:
        raise RuntimeError(
            f"W8A16 relative L2 too large: {relative_l2}"
        )

    bf16_ms = bench(baseline)
    w8_ms = bench(candidate)

    print(
        f" BF16={bf16_ms:.4f}ms "
        f"W8A16={w8_ms:.4f}ms "
        f"speedup={bf16_ms / w8_ms:.3f}x "
        f"relative_L2={relative_l2:.5f}",
        flush=True,
    )

    return {
        "mode": "decode",
        "name": name,
        "weight_shape": [n, k],
        "bf16_ms": bf16_ms,
        "w8a16_ms": w8_ms,
        "speedup": bf16_ms / w8_ms,
        "relative_l2": relative_l2,
        "status": "pass",
    }


def test_prefill(m):
    print(
        f"\n[PREFILL GATE-UP FUSION] "
        f"M={m}, H={H}, I={I}",
        flush=True,
    )

    w = torch.randn(
        (2 * I, H), device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn(
        (m, H), device="cuda", dtype=torch.bfloat16
    )

    proj = torch.empty(
        (m, 2 * I), device="cuda", dtype=torch.bfloat16
    )
    ref = torch.empty(
        (m, I), device="cuda", dtype=torch.bfloat16
    )
    out = torch.empty_like(ref)

    # Baseline：cuBLAS GEMM + 一次融合 SwiGLU
    def baseline():
        torch.mm(x, w.T, out=proj)
        silu_mul[(triton.cdiv(m * I, 1024),)](
            proj, ref, m, I, 1024
        )

    # Candidate：Gate/Up 两个投影及 SwiGLU 同一 Kernel
    def fused():
        gateup_fused[(
            triton.cdiv(m, 32) * triton.cdiv(I, 64),
        )](
            x, w, out,
            m, H, I,
            32, 64, 64, 4,
            num_warps=4,
            num_stages=2,
        )

    baseline()
    fused()
    torch.cuda.synchronize()

    sample = out[:32].float()
    reference = ref[:32].float()

    relative_l2 = (
        (sample - reference).norm()
        / reference.norm().clamp_min(1e-12)
    ).item()

    if relative_l2 >= 0.02:
        raise RuntimeError(
            f"Fused relative L2 too large: {relative_l2}"
        )

    base_ms = bench(baseline)
    fused_ms = bench(fused)

    print(
        f" cuBLAS+SwiGLU={base_ms:.4f}ms "
        f"Fused_Triton={fused_ms:.4f}ms "
        f"speedup={base_ms / fused_ms:.3f}x "
        f"relative_L2={relative_l2:.5f}",
        flush=True,
    )

    return {
        "mode": "prefill",
        "M": m,
        "H": H,
        "I": I,
        "cublas_swiglu_ms": base_ms,
        "triton_fused_ms": fused_ms,
        "speedup": base_ms / fused_ms,
        "relative_l2": relative_l2,
        "status": "pass",
    }


def main():
    assert torch.cuda.is_available()

    torch.cuda.set_device(0)
    torch.manual_seed(2026)

    OUT.mkdir(parents=True, exist_ok=False)

    results = []

    print("========== EXP-015 ==========")
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"H={H}, I={I}")

    for name, n, k in [
        ("gate_up", 2 * I, H),
        ("down", H, I),
    ]:
        try:
            result = test_decode(name, n, k)
        except Exception as e:
            print("[FAILED]", name, repr(e), flush=True)
            result = {
                "mode": "decode",
                "name": name,
                "status": "failed",
                "error": repr(e),
            }

        results.append(result)

    for m in (2048, 1811):
        try:
            result = test_prefill(m)
        except Exception as e:
            print(
                "[FAILED] Prefill",
                m, repr(e), flush=True
            )
            result = {
                "mode": "prefill",
                "M": m,
                "status": "failed",
                "error": repr(e),
            }

        results.append(result)

        (OUT / "results.json").write_text(
            json.dumps(
                results, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )

    print("\n========== EXP-015 COMPLETE ==========")
    print("[REPORT]", OUT / "results.json")


if __name__ == "__main__":
    main()
