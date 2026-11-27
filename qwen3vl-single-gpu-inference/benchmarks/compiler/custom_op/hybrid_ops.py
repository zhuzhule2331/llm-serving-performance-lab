
import torch

from torch import Tensor

H = 4096
I = 12288
G = 24576

DEVICE = torch.device("cuda:0")


# ============================================================
# 1. Metadata-only validation
#
# Shared by real CUDA and FakeTensor implementations.
# Never inspect actual tensor contents here.
# ============================================================

def require(condition, message):

    torch._check(
        condition,
        lambda: message,
    )


def check_tensor(t, ndim, dtype):

    require(t.ndim == ndim, "Invalid rank")
    require(t.dtype == dtype, "Invalid dtype")
    require(t.device == DEVICE, "Expected cuda:0")
    require(t.is_contiguous(), "Expected contiguous tensor")
    require(not t.requires_grad, "Inference only")


def check_cutlass(a, w, out, kind):

    check_tensor(a, 2, torch.int8)
    check_tensor(w, 2, torch.int8)
    check_tensor(out, 2, torch.int32)

    require(
        (kind == 0) | (kind == 1),
        "Invalid CUTLASS kind",
    )

    require(a.shape[0] > 0, "M must be positive")
    require(w.shape[0] > 0, "N must be positive")
    require(a.shape[1] > 0, "K must be positive")

    require(
        a.shape[1] == w.shape[1],
        "K mismatch",
    )

    require(
        out.shape[0] == a.shape[0],
        "Output M mismatch",
    )

    require(
        out.shape[1] == w.shape[0],
        "Output N mismatch",
    )

    require(
        a.shape[1] % 16 == 0,
        "K must be aligned to 16",
    )

    require(
        w.shape[0] % 4 == 0,
        "N must be aligned to 4",
    )


def check_v7(x, wg, sg, wd, sd, mid, out):

    specs = (
        (x,   (1, H), torch.bfloat16),
        (wg,  (G, H), torch.int8),
        (sg,  (G,),   torch.float32),
        (wd,  (H, I), torch.int8),
        (sd,  (H,),   torch.float32),
        (mid, (1, I), torch.bfloat16),
        (out, (1, H), torch.bfloat16),
    )

    for tensor, shape, dtype in specs:

        check_tensor(
            tensor, len(shape), dtype
        )

        for actual, expected in zip(
            tensor.shape, shape
        ):

            require(
                actual == expected,
                "Invalid V7 shape",
            )


# ============================================================
# 2. Real-pointer validation
#
# Used ONLY in real CUDA implementation.
# FakeTensor must never enter this function.
# ============================================================

def check_addresses(readonly, writable):

    tensors = (*readonly, *writable)

    for t in tensors:

        require(
            t.data_ptr() % 16 == 0,
            "Expected 16-byte aligned address",
        )

    def interval(t):

        start = t.data_ptr()

        end = (
            start
            + t.numel() * t.element_size()
        )

        return start, end

    for i, dst in enumerate(writable):

        others = (
            *readonly,
            *writable[:i],
            *writable[i+1:],
        )

        lo, hi = interval(dst)

        for src in others:

            sl, sh = interval(src)

            require(
                hi <= sl or sh <= lo,
                "Writable buffer overlaps another tensor",
            )


# ============================================================
# 3. CUTLASS INT8 Custom Operator
#
# kind=0: LARGE
# kind=1: SMALL
#
# Mutable output, no returned tensor alias.
# ============================================================

@torch.library.custom_op(
    "hybrid_mlp::cutlass_i32_out",
    mutates_args={"out"},
    device_types="cuda",
)
def cutlass_i32_out(
    a: Tensor,
    w: Tensor,
    out: Tensor,
    kind: int,
) -> None:

    check_cutlass(a, w, out, kind)

    check_addresses(
        (a, w),
        (out,),
    )

    # Lazy import keeps FakeTensor implementation
    # independent of the CUDA library.
    import w8a8_common as a8

    method = (
        "CUTLASS_LARGE"
        if kind == 0
        else "CUTLASS_SMALL"
    )

    runner = a8.CutlassRunner(
        method, a, w, out
    )

    try:

        runner.run()

    finally:

        # Existing bridge destroys the host-side
        # handle only. It owns no CUDA workspace.
        runner.close()


@cutlass_i32_out.register_fake
def fake_cutlass_i32_out(a, w, out, kind):

    check_cutlass(a, w, out, kind)

    # Mutable operator with no returned tensors.
    return None


# ============================================================
# 4. V7 single-token complete MLP Custom Operator
# ============================================================

@torch.library.custom_op(
    "hybrid_mlp::v7_mlp_out",
    mutates_args={"mid", "out"},
    device_types="cuda",
)
def v7_mlp_out(
    x: Tensor,
    wg: Tensor,
    sg: Tensor,
    wd: Tensor,
    sd: Tensor,
    mid: Tensor,
    out: Tensor,
) -> None:

    check_v7(
        x, wg, sg, wd, sd,
        mid, out,
    )

    check_addresses(
        (x, wg, sg, wd, sd),
        (mid, out),
    )

    from fusion_backend import fused_gate_up

    from profile_common import (
        v6_backend,
        launch_c,
    )

    fused_gate_up(
        x, wg, sg, mid
    )

    v6_backend(
        mid,
        wd,
        sd,
        out[0],
        2,
        launcher=launch_c,
    )


@v7_mlp_out.register_fake
def fake_v7_mlp_out(
    x, wg, sg, wd, sd,
    mid, out,
):

    check_v7(
        x, wg, sg, wd, sd,
        mid, out,
    )

    return None


# ============================================================
# 5. Stateless functional MLP wrapper
#
# No persistent per-layer scratch buffers.
# No global handle registry.
# No hidden output aliases.
#
# All temporary tensors are owned by PyTorch.
# ============================================================

def linear(x, wq, sw, code):

    import w8a8_common as a8

    m, k = x.shape
    n = wq.shape[0]

    q = torch.empty_like(
        x,
        dtype=torch.int8,
    )

    sx = torch.empty(
        (m,),
        dtype=torch.float32,
        device=x.device,
    )

    out = torch.empty(
        (m, n),
        dtype=torch.bfloat16,
        device=x.device,
    )

    a8.quantize_x(x, q, sx)

    if code == "T":

        a8.run_triton(
            q, wq, sx, sw,
            out, True,
        )

    elif code in ("S", "L"):

        accum = torch.empty(
            (m, n),
            dtype=torch.int32,
            device=x.device,
        )

        kind = 1 if code == "S" else 0

        torch.ops.hybrid_mlp.cutlass_i32_out(
            q, wq, accum, kind
        )

        a8.epilogue(
            accum, sx, sw, out
        )

    else:

        raise ValueError(
            f"Unknown backend: {code}"
        )

    return out


def hybrid_mlp(x, wg, sg, wd, sd, method):

    require(
        x.ndim == 2,
        "Expected rank-2 activation",
    )

    require(
        x.shape[1] == H,
        "Invalid hidden size",
    )

    if method == "A16_V7":

        mid = torch.empty(
            (1, I),
            dtype=torch.bfloat16,
            device=x.device,
        )

        out = torch.empty_like(x)

        torch.ops.hybrid_mlp.v7_mlp_out(
            x, wg, sg, wd, sd,
            mid, out,
        )

        return out

    require(
        method in {
            "A8_" + g + d
            for g in "TSL"
            for d in "TSL"
        },
        "Unknown MLP backend",
    )

    gate_code, down_code = method[-2:]

    gu = linear(
        x, wg, sg, gate_code
    )

    # Preserve BF16 SiLU and multiplication semantics.
    mid = (
        torch.nn.functional.silu(
            gu[:, :I]
        )
        * gu[:, I:]
    )

    return linear(
        mid, wd, sd, down_code
    )

