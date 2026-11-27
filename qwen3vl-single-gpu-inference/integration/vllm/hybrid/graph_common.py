
import json
from pathlib import Path

import torch

from backend_common import (
    cuda_backend,
    triton_backend,
    quantize,
    load_weight,
    math_reference,
    compare,
)


DEVICE = torch.device("cuda:0")

torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

RECORDS = []


# ============================================================
# 1. CustomOp registration
# ============================================================

@torch.library.custom_op(
    "kernel01::w8_cuda_out",
    mutates_args=("out",),
    device_types="cuda",
)
def w8_cuda_out(
    x: torch.Tensor,
    q: torch.Tensor,
    s: torch.Tensor,
    out: torch.Tensor,
    version: int,
) -> None:

    cuda_backend(x, q, s, out, version)


# Fake kernel must not access real device pointers.
@w8_cuda_out.register_fake
def _(
    x,
    q,
    s,
    out,
    version,
):

    torch._check(x.ndim == 2)
    torch._check(q.ndim == 2)
    torch._check(s.ndim == 1)
    torch._check(out.ndim == 1)

    torch._check(x.shape[0] == 1)
    torch._check(x.shape[1] == q.shape[1])
    torch._check(s.shape[0] == q.shape[0])
    torch._check(out.shape[0] == q.shape[0])

    return None


OP = torch.ops.kernel01.w8_cuda_out.default

print("\n========== CUSTOM OP ==========")

print("Schema:", OP._schema)

assert "Tensor(a" in str(OP._schema)

print("CustomOp registration: PASS")


# ============================================================
# 2. Registration contract test
# ============================================================

def test_opcheck():

    n, k = 37, 1031

    x = torch.randn(
        (1, k),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    q = torch.randint(
        -127, 128,
        (n, k),
        dtype=torch.int8,
        device=DEVICE,
    )

    s = torch.full(
        (n,),
        0.01,
        dtype=torch.float32,
        device=DEVICE,
    )

    out = torch.zeros(
        n,
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    for version in (3, 5):

        result = torch.library.opcheck(
            OP,
            (x, q, s, out, version),
            test_utils=(
                "test_schema",
                "test_faketensor",
            ),
        )

        print(
            f"V{version} opcheck:",
            result,
        )

        assert all(
            v == "SUCCESS"
            for v in result.values()
        )

    torch.cuda.synchronize()

    print("Registration contract: PASS")


# ============================================================
# 3. Unified dispatcher
# ============================================================

def run_backend(
    backend,
    x,
    q,
    s,
    out,
):

    if backend == "TRITON":

        triton_backend(
            x, q, s, out
        )

    elif backend == "CUDA_V3":

        OP(
            x, q, s, out, 3
        )

    elif backend == "CUDA_V5":

        OP(
            x, q, s, out, 5
        )

    else:
        raise ValueError(backend)


# ============================================================
# 4. Eager reference
# ============================================================

def eager_output(
    backend,
    x,
    q,
    s,
):

    out = torch.full(
        (q.shape[0],),
        float("nan"),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    # CUDA reference directly invokes the previously
    # validated C ABI instead of the CustomOp.
    if backend == "CUDA_V3":

        cuda_backend(
            x, q, s, out, 3
        )

    elif backend == "CUDA_V5":

        cuda_backend(
            x, q, s, out, 5
        )

    else:

        triton_backend(
            x, q, s, out
        )

    return out


# ============================================================
# 5. Graph capture and replay
# ============================================================

@torch.no_grad()
def validate_graph(
    case,
    backend,
    q,
    s,
    inputs,
    math_refs,
):

    n, k = q.shape

    # Keep these tensors alive for the entire graph lifetime.
    static_x = torch.empty(
        (1, k),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    static_y = torch.empty(
        (n,),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    input_ptr = static_x.data_ptr()
    output_ptr = static_y.data_ptr()

    eager_refs = [
        eager_output(backend, x, q, s)
        for x in inputs
    ]

    main = torch.cuda.current_stream(DEVICE)
    side = torch.cuda.Stream(device=DEVICE)

    side.wait_stream(main)


    # --------------------------------------------------------
    # A. Eager non-default-stream dependency test
    # --------------------------------------------------------

    with torch.cuda.stream(side):

        # Producer
        static_x.copy_(inputs[0])

        static_y.fill_(float("nan"))

        # Custom operator
        run_backend(
            backend,
            static_x,
            q,
            s,
            static_y,
        )

        # Consumer
        consumed = static_y.clone()

    side.synchronize()

    assert torch.equal(
        consumed,
        eager_refs[0],
    ), f"{backend}: async eager mismatch"

    print(
        f"{backend}: "
        "non-default stream dependency PASS"
    )


    # --------------------------------------------------------
    # B. Warmup
    # --------------------------------------------------------

    with torch.cuda.stream(side):

        static_x.copy_(inputs[0])

        for _ in range(5):

            run_backend(
                backend,
                static_x,
                q,
                s,
                static_y,
            )

    side.synchronize()


    # --------------------------------------------------------
    # C. CUDA Graph Capture
    # --------------------------------------------------------

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(
        graph,
        stream=side,
    ):

        run_backend(
            backend,
            static_x,
            q,
            s,
            static_y,
        )

    print(f"{backend}: capture PASS")


    # --------------------------------------------------------
    # D. Replay with changing input
    # --------------------------------------------------------

    previous = None

    for i, new_x in enumerate(inputs):

        with torch.cuda.stream(side):

            static_x.copy_(new_x)

            # Poison the previous output to ensure that
            # replay actually writes a fresh result.
            static_y.fill_(float("nan"))

            graph.replay()

            consumed = static_y.clone()

        side.synchronize()

        assert static_x.data_ptr() == input_ptr
        assert static_y.data_ptr() == output_ptr

        assert torch.isfinite(
            consumed
        ).all().item()

        exact = torch.equal(
            consumed,
            eager_refs[i],
        )

        if not exact:

            compare(
                f"{backend} replay vs eager",
                consumed,
                eager_refs[i],
            )

            raise RuntimeError(
                f"{backend}: replay/eager mismatch"
            )

        metrics = compare(
            f"{backend} replay {i} vs FP64",
            consumed,
            math_refs[i],
        )

        assert metrics["rel_l2"] <= 0.005

        # The second input is the negation of the first.
        # Its result must not remain stale.
        if i == 1:

            assert previous is not None

            assert not torch.equal(
                consumed,
                previous,
            ), "Stale graph output detected"

        previous = consumed

        RECORDS.append({
            "case": case,
            "shape": [n, k],
            "backend": backend,
            "replay": i,
            "exact_eager": exact,
            "stable_pointers": True,
            **metrics,
        })

        print(
            f"{backend}: replay {i} PASS "
            "exact_eager=True"
        )

    side.synchronize()

    del graph

    print(f"{backend}: GRAPH PASS")


# ============================================================
# 6. Test a fixed weight matrix
# ============================================================

@torch.no_grad()
def run_case(name, q, s):

    n, k = q.shape

    print(
        f"\n===== {name}: "
        f"N={n} K={k} ====="
    )

    x0 = torch.randn(
        (1, k),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    x1 = -x0

    x2 = torch.randn(
        (1, k),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    inputs = [
        x0.contiguous(),
        x1.contiguous(),
        x2.contiguous(),
    ]

    refs = [
        math_reference(x, q, s)
        for x in inputs
    ]

    for backend in (
        "TRITON",
        "CUDA_V3",
        "CUDA_V5",
    ):

        validate_graph(
            name,
            backend,
            q,
            s,
            inputs,
            refs,
        )

    torch.cuda.synchronize()


# ============================================================
# 7. Synthetic boundary cases
# ============================================================

def test_synthetic():

    for n, k in (
        (5, 7),
        (37, 1031),
        (37, 1040),
    ):

        q = torch.randint(
            -127, 128,
            (n, k),
            dtype=torch.int8,
            device=DEVICE,
        )

        q[0].zero_()

        s = (
            torch.rand(
                n,
                device=DEVICE,
            ) * 0.01 + 0.001
        )

        run_case(
            "SYNTHETIC",
            q.contiguous(),
            s.contiguous(),
        )


# ============================================================
# 8. Real Qwen3-VL weights
# ============================================================

@torch.no_grad()
def test_real():

    for name in (
        "GATE_UP",
        "DOWN",
    ):

        if name == "GATE_UP":

            gate = load_weight("gate_proj")
            up = load_weight("up_proj")

            w = torch.cat(
                (gate, up),
                dim=0,
            ).to(
                DEVICE,
                dtype=torch.bfloat16,
            )

            del gate, up

            assert w.shape == (
                24576, 4096
            )

        else:

            w = load_weight(
                "down_proj"
            ).to(
                DEVICE,
                dtype=torch.bfloat16,
            )

            assert w.shape == (
                4096, 12288
            )

        q, s = quantize(
            w.contiguous()
        )

        del w

        run_case(
            name,
            q,
            s,
        )

        del q, s

        torch.cuda.synchronize()
        torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================
