
import torch
import torch.nn.functional as F

from torch import Tensor

I = 12288


def check_input(gu):

    torch._check(
        gu.ndim == 2,
        lambda: "Expected rank-2 Gate/Up tensor",
    )

    torch._check(
        gu.shape[1] == 2 * I,
        lambda: "Invalid Gate/Up width",
    )

    torch._check(
        gu.dtype == torch.bfloat16,
        lambda: "Expected BF16",
    )

    torch._check(
        gu.device.type == "cuda",
        lambda: "Expected CUDA tensor",
    )


@torch.library.custom_op(
    "hybrid_mlp::strict_swiglu",
    mutates_args=(),
    device_types="cuda",
)
def strict_swiglu(gu: Tensor) -> Tensor:

    check_input(gu)

    # Keep these as separate eager operations.
    #
    # SiLU produces a materialized BF16 tensor.
    # Multiplication consumes that rounded tensor.
    #
    # No change to the original numerical semantics.

    gate = gu[:, :I]
    up = gu[:, I:]

    silu = F.silu(gate)

    return silu * up


@strict_swiglu.register_fake
def fake_strict_swiglu(gu):

    check_input(gu)

    return gu.new_empty(
        (gu.shape[0], I)
    )

