import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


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
