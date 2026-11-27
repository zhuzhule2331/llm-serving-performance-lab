import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def quant_kernel(
    X, Q, S,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):

    row = tl.program_id(0)

    col = tl.arange(0, BLOCK)

    x = tl.load(
        X + row * K + col,
        mask=col < K,
        other=0,
    ).to(tl.float32)

    amax = tl.max(tl.abs(x), axis=0)

    scale = tl.div_rn(
        tl.maximum(amax, 1e-8),
        127.0,
    )

    value = libdevice.rint(
        tl.div_rn(x, scale)
    )

    value = tl.maximum(
        -127.0,
        tl.minimum(127.0, value),
    )

    tl.store(
        Q + row * K + col,
        value.to(tl.int8),
        mask=col < K,
    )

    tl.store(S + row, scale)


def quantize_x(x, q, s):

    m, k = x.shape

    return quant_kernel[(m,)](
        x, q, s,
        k,
        triton.next_power_of_2(k),
        num_warps=8 if k > 4096 else 4,
    )


@triton.jit(
    do_not_specialize=["M"]
)
def triton_gemm(
    A, W, SX, SW, OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    FUSED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):

    pid = tl.program_id(0)

    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)

    group_size = GROUP_M * npn

    gid = pid // group_size

    first_m = gid * GROUP_M

    actual_group_m = tl.minimum(
        npm - first_m,
        GROUP_M,
    )

    pid_m = (
        first_m
        + (pid % group_size)
        % actual_group_m
    )

    pid_n = (
        (pid % group_size)
        // actual_group_m
    )

    rm = (
        pid_m * BM
        + tl.arange(0, BM)
    )

    rn = (
        pid_n * BN
        + tl.arange(0, BN)
    )

    rk = tl.arange(0, BK)

    acc = tl.zeros(
        (BM, BN),
        dtype=tl.int32,
    )

    for step in range(
        tl.cdiv(K, BK)
    ):

        kk = step * BK + rk

        a = tl.load(
            A
            + rm[:, None] * K
            + kk[None, :],

            mask=(
                (rm[:, None] < M)
                & (kk[None, :] < K)
            ),

            other=0,
        )

        b = tl.load(
            W
            + rn[None, :] * K
            + kk[:, None],

            mask=(
                (rn[None, :] < N)
                & (kk[:, None] < K)
            ),

            other=0,
        )

        acc = tl.dot(a, b, acc, out_dtype=tl.int32)

    offsets = (
        rm[:, None] * N
        + rn[None, :]
    )

    mask = (
        (rm[:, None] < M)
        & (rn[None, :] < N)
    )

    if FUSED:

        sx = tl.load(
            SX + rm,
            mask=rm < M,
            other=0,
        )

        sw = tl.load(
            SW + rn,
            mask=rn < N,
            other=0,
        )

        y = (
            acc.to(tl.float32)
            * sx[:, None]
            * sw[None, :]
        )

        tl.store(
            OUT + offsets,
            y.to(tl.bfloat16),
            mask=mask,
        )

    else:

        tl.store(
            OUT + offsets,
            acc,
            mask=mask,
        )


def run_triton(
    aq, wq, sx, sw, out,
    fused,
):

    m, k = aq.shape
    n = wq.shape[0]

    grid = (
        triton.cdiv(m, 64)
        * triton.cdiv(n, 128),
    )

    return triton_gemm[grid](
        aq, wq, sx, sw, out,
        m, n, k,
        fused,
        64, 128, 128, 4,
        num_warps=4,
        num_stages=3,
    )


@triton.jit
def epilogue_kernel(
    D, SX, SW, Y,
    M,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):

    i = (
        tl.program_id(0) * BLOCK
        + tl.arange(0, BLOCK)
    )

    valid = i < M * N

    row = i // N
    col = i % N

    d = tl.load(
        D + i,
        mask=valid,
        other=0,
    ).to(tl.float32)

    sx = tl.load(
        SX + row,
        mask=valid,
        other=0,
    )

    sw = tl.load(
        SW + col,
        mask=valid,
        other=0,
    )

    y = d * sx * sw

    tl.store(
        Y + i,
        y.to(tl.bfloat16),
        mask=valid,
    )


def epilogue(d, sx, sw, y):

    m, n = y.shape

    return epilogue_kernel[
        (triton.cdiv(m * n, 1024),)
    ](
        d, sx, sw, y,
        m, n, 1024,
        num_warps=4,
    )
