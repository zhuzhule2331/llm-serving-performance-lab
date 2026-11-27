
import gc
import json
import math

from pathlib import Path
from collections import Counter

import torch
import torch.nn.functional as F

import w8a8_common as a8

from backend_common import triton_backend

from profile_common import (
    v6_backend,
    launch_c,
)

from fusion_backend import fused_gate_up

from hybrid_runtime import (
    Dispatcher,
    MLPWeights,
    MLPPlan,
    H, I, G,
    DEVICE,
)

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("SiLU OUT schema:", torch.ops.aten.silu.out._schema)

dispatcher = Dispatcher()

MEASURED = (
    1, 2, 4, 8, 16, 32,
    64, 96, 128, 192, 256,
)

FALLBACK = (
    3, 5, 12, 24, 48,
    80, 160, 224, 257,
    512, 1024, 2048,
)

ALL_M = MEASURED + FALLBACK

RECORDS = []
GUARDS = []

print("========== LOAD REAL WEIGHTS ==========")

wbf, wgq, wgs = a8.load_projection(
    "GATE_UP"
)

del wbf

wbf, wdq, wds = a8.load_projection(
    "DOWN"
)

del wbf

weights = MLPWeights(
    wgq, wgs, wdq, wds
)

torch.cuda.synchronize()


def make_input(m, seed, pattern):

    gen = torch.Generator(
        device=DEVICE
    ).manual_seed(seed)

    x = torch.randn(
        (m, H),
        generator=gen,
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    if pattern == "ZERO":

        x.zero_()

    elif pattern == "NEGATIVE":

        x.abs_().neg_()

    return x


def ref_a8_linear(x, wq, sw):

    m, k = x.shape
    n = wq.shape[0]

    q = torch.empty_like(
        x, dtype=torch.int8
    )

    sx = torch.empty(
        m,
        dtype=torch.float32,
        device=DEVICE,
    )

    out = torch.empty(
        (m, n),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    a8.quantize_x(x, q, sx)

    a8.run_triton(
        q, wq, sx, sw,
        out, True,
    )

    return out


def reference(x, method):

    if method == "A16_V7":

        mid = torch.empty(
            (1, I),
            dtype=torch.bfloat16,
            device=DEVICE,
        )

        y = torch.empty_like(x)

        fused_gate_up(
            x, wgq, wgs, mid
        )

        v6_backend(
            mid, wdq, wds, y[0],
            2, launcher=launch_c,
        )

        return y

    gu = ref_a8_linear(
        x, wgq, wgs
    )

    mid = (
        F.silu(gu[:, :I])
        * gu[:, I:]
    )

    return ref_a8_linear(
        mid, wdq, wds
    )


def reference_a16_triton(x):

    gu = torch.empty(
        G,
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    y = torch.empty_like(x)

    triton_backend(
        x, wgq, wgs, gu
    )

    mid = (
        F.silu(gu[:I])
        * gu[I:]
    ).reshape(1, I)

    triton_backend(
        mid, wdq, wds, y[0]
    )

    return y


def rel_l2(a, b):

    a = a.float()
    b = b.float()

    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b)
          .clamp_min(1e-12)
    ).item()


def expect_rejection(label, fn):

    try:

        fn()

    except ValueError as exc:

        print(
            f"GUARD_PASS {label}: {exc}"
        )

        GUARDS.append(label)

        return

    raise AssertionError(
        f"Expected rejection: {label}"
    )


def check_result(
    m, method, pattern,
    execution, actual, expected
):

    assert torch.isfinite(actual).all().item()

    assert torch.equal(
        actual, expected
    ), (
        m, method, pattern,
        execution,
        rel_l2(actual, expected),
    )

    if pattern == "ZERO":

        assert (
            torch.count_nonzero(actual)
            .item() == 0
        )

    record = {
        "m": m,
        "method": method,
        "pattern": pattern,
        "execution": execution,
        "exact": actual.numel(),
        "total": actual.numel(),
    }

    RECORDS.append(record)

    print(
        f"{execution:12s} "
        f"M={m:4d} "
        f"{method:10s} "
        f"{pattern:8s} "
        f"exact={actual.numel()}"
        f"/{actual.numel()} PASS",
        flush=True,
    )


def run_case(m):

    print(
        f"\n========== M={m} ==========",
        flush=True,
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        plan = MLPPlan(
            weights,
            dispatcher,
            m,
        )

        method = plan.method

        if m in FALLBACK:

            assert method == "A8_TT"

        print(
            "PLAN",
            "method=", method,
            "scratch_bytes=",
            plan.scratch_bytes(),
            "CUTLASS_handles=",
            len(plan.runners),
        )

        x1 = make_input(
            m, 100 + m, "RANDOM"
        )

        y1 = torch.empty_like(x1)

        # Compile and warm up before capture.

        plan.forward_into(x1, y1)

        stream.synchronize()

        ref1 = reference(x1, method)

        check_result(
            m, method, "RANDOM",
            "EAGER", y1, ref1,
        )

        if m == 1:

            old = reference_a16_triton(
                x1
            )

            err = rel_l2(y1, old)

            assert err <= 0.005

            print(
                f"A16_REFERENCE rel_L2="
                f"{err:.9f} PASS"
            )

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(
            graph, stream=stream
        ):

            plan.forward_into(x1, y1)

        y1.fill_(float("nan"))

        graph.replay()

        stream.synchronize()

        check_result(
            m, method, "RANDOM",
            "GRAPH", y1, ref1,
        )

        # Run eager with completely different
        # external tensor addresses.

        x2 = make_input(
            m, 200 + m, "NEGATIVE"
        )

        y2 = torch.empty_like(x2)

        assert (
            x1.data_ptr()
            != x2.data_ptr()
        )

        assert (
            y1.data_ptr()
            != y2.data_ptr()
        )

        old_y1 = y1.clone()

        plan.forward_into(x2, y2)

        ref2 = reference(x2, method)

        check_result(
            m, method, "NEGATIVE",
            "NEW_POINTER", y2, ref2,
        )

        assert torch.equal(
            y1, old_y1
        )

        # The original captured graph must still
        # operate on its original external pointers.

        for pattern, seed in (
            ("NEGATIVE", 300 + m),
            ("ZERO", 400 + m),
        ):

            x1.copy_(
                make_input(
                    m, seed, pattern
                )
            )

            ref = reference(
                x1, method
            )

            y1.fill_(float("nan"))

            graph.replay()

            stream.synchronize()

            check_result(
                m, method, pattern,
                "REPLAY", y1, ref,
            )

        # Repeated replay with unchanged input.

        x1.copy_(
            make_input(
                m, 500 + m, "RANDOM"
            )
        )

        ref = reference(
            x1, method
        )

        for _ in range(5):

            graph.replay()

        stream.synchronize()

        check_result(
            m, method, "RANDOM",
            "REPLAY_X5", y1, ref,
        )

        if m == 1:

            expect_rejection(
                "overlapping_buffers",
                lambda:
                    plan.forward_into(x1, x1),
            )

            expect_rejection(
                "invalid_shape",
                lambda:
                    plan.forward_into(
                        x1[:, :-1], y1
                    ),
            )

            expect_rejection(
                "invalid_dtype",
                lambda:
                    plan.forward_into(
                        x1.float(), y1
                    ),
            )

            wrong_layout = torch.empty(
                (1, H * 2),
                dtype=torch.bfloat16,
                device=DEVICE,
            )[:, ::2]

            expect_rejection(
                "non_contiguous",
                lambda:
                    plan.forward_into(
                        wrong_layout, y1
                    ),
            )

            expect_rejection(
                "cpu_tensor",
                lambda:
                    plan.forward_into(
                        x1.cpu(), y1
                    ),
            )

            other_stream = (
                torch.cuda.Stream()
            )

            with torch.cuda.stream(
                other_stream
            ):

                expect_rejection(
                    "wrong_stream",
                    lambda:
                        plan.forward_into(
                            x1, y1
                        ),
                )

        # Destroy the graph before releasing plan
        # scratch buffers and CUTLASS handles.

        stream.synchronize()

        del graph

        gc.collect()

        plan.close()
        plan.close()

        if m == 1:

            expect_rejection(
                "closed_plan",
                lambda:
                    plan.forward_into(x1, y1),
            )

        assert plan.closed
        assert not plan.runners

        print(
            f"LIFECYCLE_PASS M={m}"
        )

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    print(
        f"CASE_PASS M={m}",
        flush=True,
    )


expect_rejection(
    "M_zero",
    lambda: dispatcher.select(0),
)

expect_rejection(
    "M_out_of_range",
    lambda: dispatcher.select(2049),
)

for m in ALL_M:

    run_case(m)

    gc.collect()

    torch.cuda.empty_cache()

assert len(ALL_M) == 23
assert len(RECORDS) == 138
assert len(GUARDS) == 9

keys = Counter(
    (
        r["m"],
        r["pattern"],
        r["execution"],
    )
    for r in RECORDS
)

expected = {
    (m, pattern, execution)
    for m in ALL_M
    for pattern, execution in (
        ("RANDOM", "EAGER"),
        ("RANDOM", "GRAPH"),
        ("NEGATIVE", "NEW_POINTER"),
        ("NEGATIVE", "REPLAY"),
        ("ZERO", "REPLAY"),
        ("RANDOM", "REPLAY_X5"),
    )
}

assert keys == Counter(expected)

for r in RECORDS:

    assert r["exact"] == r["total"]

result = {
    "measured_shapes": list(MEASURED),
    "fallback_shapes": list(FALLBACK),
    "correctness": RECORDS,
    "guards": GUARDS,
    "policy": dispatcher.config,
}

Path("runtime_test_results.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== RUNTIME SUMMARY ==========")

print("Measured shapes:", len(MEASURED))
print("Fallback shapes:", len(FALLBACK))
print("Total shape tests:", len(ALL_M))
print("Exact validations:", len(RECORDS))
print("Guard tests:", len(GUARDS))

print(
    "Verified output elements:",
    sum(r["total"] for r in RECORDS),
)

print("CUDA Graph lifecycle: PASS")
print("External pointer independence: PASS")
print("Runtime correctness: PASS")

print("KERNEL01_08A_WORKLOAD_PASS")

