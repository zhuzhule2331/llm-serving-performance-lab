
import json
from pathlib import Path

import torch
from torch import Tensor

H = 4096
I = 12288
G = 24576

CONFIG = json.loads(
    Path(__file__).with_name(
        "runtime_policy.json"
    ).read_text()
)

POLICY = {
    int(k): v
    for k, v in CONFIG["policy"].items()
}

MAX_M = CONFIG["max_m"]


def require(condition, message):

    torch._check(
        condition,
        lambda: message,
    )


def select_backend(m):

    if not 1 <= m <= MAX_M:

        raise ValueError(
            f"Unsupported M={m}, maximum={MAX_M}"
        )

    return POLICY.get(
        m, CONFIG["fallback"]
    )


def check_metadata(x, wg, sg, wd, sd):

    require(x.ndim == 2, "Expected rank-2 input")
    require(x.shape[1] == H, "Invalid hidden size")
    require(x.shape[0] > 0, "Empty input")
    require(x.shape[0] <= MAX_M, "M exceeds pilot limit")

    require(x.dtype == torch.bfloat16, "Expected BF16")
    require(x.device == torch.device("cuda:0"), "Expected cuda:0")
    require(x.is_contiguous(), "Expected contiguous input")
    require(not x.requires_grad, "Inference only")

    specs = (
        (wg, (G, H), torch.int8),
        (sg, (G,), torch.float32),
        (wd, (H, I), torch.int8),
        (sd, (H,), torch.float32),
    )

    for t, shape, dtype in specs:

        require(t.ndim == len(shape), "Invalid weight rank")
        require(t.dtype == dtype, "Invalid weight dtype")
        require(t.device == x.device, "Weight device mismatch")
        require(t.is_contiguous(), "Non-contiguous weight")
        require(not t.requires_grad, "Inference-only weights")

        for actual, expected in zip(t.shape, shape):

            require(
                actual == expected,
                "Invalid weight shape",
            )


@torch.library.custom_op(
    "hybrid_mlp::dispatch_mlp",
    mutates_args=(),
    device_types="cuda",
)
def dispatch_mlp(
    x: Tensor,
    wg: Tensor,
    sg: Tensor,
    wd: Tensor,
    sd: Tensor,
) -> Tensor:

    check_metadata(x, wg, sg, wd, sd)

    # Import GPU execution helpers lazily.
    # Registering the outer operator itself does
    # not load model weights or allocate scratch.

    from hybrid_ops import hybrid_mlp

    method = select_backend(
        x.shape[0]
    )

    result = hybrid_mlp(
        x, wg, sg, wd, sd, method
    )

    import os

    if os.getenv("MLP_W8_HYBRID_GRAPH_AUDIT") == "1":

        from graph_audit import record_dispatch

        record_dispatch(x, wg, wd, method)

    return result


@dispatch_mlp.register_fake
def fake_dispatch_mlp(x, wg, sg, wd, sd):

    check_metadata(x, wg, sg, wd, sd)

    return x.new_empty(
        (x.shape[0], H)
    )

