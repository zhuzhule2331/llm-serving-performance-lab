import json
from datetime import datetime
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
import triton.testing

from exp016_real_mlp import (
    H, I, find_checkpoint, load_weights, quantize, rel_l2
)

OUT = Path(__file__).resolve().parent / (
    "exp017_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)

# BM, BN, BK, num_warps
CONFIGS = [
    (32, 128, 64, 4),
    (64, 128, 64, 4),
    (64, 128, 128, 4),
    (64, 256, 64, 8),
]


@triton.jit
def quantize_activations(
    X, XQ, XS,
    K: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.arange(0, BK)

    v = tl.load(
        X + row * K + k,
        mask=k < K,
        other=0,
    ).to(tl.float32)

    # 每个输入 Token 单独计算 Scale
    scale = tl.maximum(
        tl.max(tl.abs(v), 0), 1e-8
    ) / 127.0

    q = tl.minimum(
        tl.maximum(
            libdevice.nearbyint(v / scale),
            -127.0,
        ),
        127.0,
    ).to(tl.int8)

    tl.store(
        XQ + row * K + k,
        q,
        mask=k < K,
    )

    tl.store(XS + row, scale)


@triton.jit
def w8a8_matmul(
    XQ, XS, WQ, WS, Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)

    n_m = tl.cdiv(M, BM)
    n_n = tl.cdiv(N, BN)

    group_size = GROUP_M * n_n
    group = pid // group_size

    first_m = group * GROUP_M

    actual_m = tl.minimum(
        n_m - first_m,
        GROUP_M,
    )

    pm = first_m + (
        pid % group_size
    ) % actual_m

    pn = (
        pid % group_size
    ) // actual_m

    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)

    # INT8 Tensor Core 计算，INT32 累加
    acc = tl.zeros((BM, BN), tl.int32)

    for step in range(tl.cdiv(K, BK)):
        k = step * BK + kk

        a = tl.load(
            XQ + rows[:, None] * K + k[None, :],
            mask=(
                (rows[:, None] < M)
                & (k[None, :] < K)
            ),
            other=0,
        )

        w = tl.load(
            WQ + cols[:, None] * K + k[None, :],
            mask=(
                (cols[:, None] < N)
                & (k[None, :] < K)
            ),
            other=0,
        )

        acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)

    x_scale = tl.load(
        XS + rows,
        mask=rows < M,
        other=0,
    )

    w_scale = tl.load(
        WS + cols,
        mask=cols < N,
        other=0,
    )

    result = (
        acc.to(tl.float32)
        * x_scale[:, None]
        * w_scale[None, :]
    )

    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        result.to(tl.bfloat16),
        mask=(
            (rows[:, None] < M)
            & (cols[None, :] < N)
        ),
    )


def bench(fn):
    return float(
        triton.testing.do_bench(
            fn, warmup=20, rep=50
        )
    )


def main():
    torch.cuda.set_device(0)
    torch.manual_seed(2026)

    free, _ = torch.cuda.mem_get_info()

    if free < 4 * 2**30:
        raise RuntimeError(
            "GPU 空闲显存不足 4 GiB，先停止其他任务"
        )

    OUT.mkdir(parents=True, exist_ok=False)

    print("[OUT]", OUT, flush=True)
    print(
        "[LOAD] Qwen3-VL real layer-0 Gate/Up",
        flush=True,
    )

    raw = load_weights(find_checkpoint())

    w = torch.cat(
        (raw["gate"], raw["up"]), dim=0
    ).to("cuda", dtype=torch.bfloat16)

    del raw

    n, k = w.shape
    assert (n, k) == (2 * I, H)

    # 量化权重只进行一次
    wq, ws = quantize(w)

    print(
        "[WEIGHT] Per-output-channel INT8",
        flush=True,
    )

    results = []

    for m in (128, 1811, 2048):
        print(
            f"\n========== M={m} ==========",
            flush=True,
        )

        x = torch.randn(
            (m, k),
            device="cuda",
            dtype=torch.bfloat16,
        )

        xq = torch.empty(
            (m, k),
            device="cuda",
            dtype=torch.int8,
        )

        xs = torch.empty(
            m,
            device="cuda",
            dtype=torch.float32,
        )

        ref = torch.empty(
            (m, n),
            device="cuda",
            dtype=torch.bfloat16,
        )

        y = torch.empty_like(ref)

        def bf16():
            torch.mm(x, w.T, out=ref)

        def qact():
            quantize_activations[(m,)](
                x, xq, xs,
                k,
                triton.next_power_of_2(k),
                num_warps=4,
            )

        def mm(cfg):
            bm, bn, bk, nw = cfg

            grid = (
                triton.cdiv(m, bm)
                * triton.cdiv(n, bn),
            )

            w8a8_matmul[grid](
                xq, xs, wq, ws, y,
                m, n, k,
                bm, bn, bk, 4,
                num_warps=nw,
                num_stages=3,
            )

        bf16()
        qact()
        torch.cuda.synchronize()

        baseline_before = bench(bf16)
        quant_ms = bench(qact)

        candidates = []

        for cfg in CONFIGS:
            rec = {
                "M": m,
                "tile": list(cfg),
            }

            try:
                qact()
                mm(cfg)
                torch.cuda.synchronize()

                # 检查 INT8 Kernel 与量化数学参考
                math_ref = (
                    xq[:8].float()
                    @ wq[:128].float().T
                ) * (
                    xs[:8, None] * ws[None, :128]
                )

                kernel_error = rel_l2(
                    y[:8, :128],
                    math_ref,
                )

                # 同时检查与原始 BF16 模型的差异
                model_error = rel_l2(y, ref)

                if (
                    not torch.isfinite(y).all().item()
                    or kernel_error > 0.02
                ):
                    raise AssertionError(
                        "INT8 kernel reference mismatch: "
                        f"{kernel_error:.5f}"
                    )

                if model_error > 0.06:
                    raise AssertionError(
                        "BF16 relative error too large: "
                        f"{model_error:.5f}"
                    )

                matmul_ms = bench(
                    lambda: mm(cfg)
                )

                # 正式候选：包含激活量化开销
                total_ms = bench(
                    lambda: (qact(), mm(cfg))
                )

                rec.update({
                    "status": "pass",
                    "quant_ms": quant_ms,
                    "matmul_ms": matmul_ms,
                    "total_ms": total_ms,
                    "kernel_reference_rel_l2": kernel_error,
                    "bf16_rel_l2": model_error,
                })

                candidates.append(rec)

                print(
                    f"Tile={cfg} "
                    f"quant={quant_ms:.4f}ms "
                    f"matmul={matmul_ms:.4f}ms "
                    f"total={total_ms:.4f}ms "
                    f"relL2={model_error:.5f}",
                    flush=True,
                )

            except Exception as exc:
                rec.update({
                    "status": "failed",
                    "error": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                })

                print(
                    "[FAILED]",
                    cfg,
                    rec["error"],
                    flush=True,
                )

            results.append(rec)

            (OUT / "results.json").write_text(
                json.dumps(
                    results,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        baseline_after = bench(bf16)

        bf16_ms = (
            baseline_before + baseline_after
        ) / 2

        if candidates:
            best = min(
                candidates,
                key=lambda r: r["total_ms"],
            )

            print(
                f"\n[BEST] M={m} "
                f"BF16={bf16_ms:.4f}ms "
                f"W8A8_total={best['total_ms']:.4f}ms "
                f"speedup={bf16_ms / best['total_ms']:.3f}x "
                f"tile={best['tile']} "
                f"BF16_before_after="
                f"{baseline_before:.4f}/"
                f"{baseline_after:.4f}ms",
                flush=True,
            )

        else:
            print(
                f"[NO PASS] M={m}",
                flush=True,
            )

        del x, xq, xs, ref, y

    print(
        "\n========== EXP-017 COMPLETE ==========",
        flush=True,
    )
    print(
        "Saved:",
        OUT / "results.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
