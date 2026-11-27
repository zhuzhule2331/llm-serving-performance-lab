
import gc
import json

from pathlib import Path
from collections import Counter

import torch

from hybrid_ops import (
    hybrid_mlp,
    DEVICE,
    H, I, G,
)

import w8a8_common as a8

from hybrid_runtime import (
    Dispatcher,
    MLPWeights,
    MLPPlan,
)

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

dispatcher = Dispatcher()

CHECKS = []
OPCHECKS = []
CORE_CHECKS = []
GUARDS = []

TEST_MS = (
    1, 2, 3, 16,
    96, 128, 192, 256, 512,
)

print("========== OPERATOR SCHEMAS ==========")

cutlass_op = (
    torch.ops.hybrid_mlp
    .cutlass_i32_out.default
)

v7_op = (
    torch.ops.hybrid_mlp
    .v7_mlp_out.default
)

print(cutlass_op._schema)
print(v7_op._schema)

assert (
    cutlass_op._schema.arguments[2]
    .alias_info.is_write
)

assert (
    v7_op._schema.arguments[5]
    .alias_info.is_write
)

assert (
    v7_op._schema.arguments[6]
    .alias_info.is_write
)

assert len(cutlass_op._schema.returns) == 0
assert len(v7_op._schema.returns) == 0

print("SCHEMA_MUTATION_PASS")


# ============================================================
# 1. Load real model weights
# ============================================================

wbf, wg, sg = a8.load_projection(
    "GATE_UP"
)

del wbf

wbf, wd, sd = a8.load_projection(
    "DOWN"
)

del wbf

weights = MLPWeights(
    wg, sg, wd, sd
)

torch.cuda.synchronize()


def make_input(m, k, seed, pattern="RANDOM"):

    gen = torch.Generator(
        device=DEVICE
    ).manual_seed(seed)

    x = torch.randn(
        (m, k),
        generator=gen,
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    if pattern == "ZERO":
        x.zero_()

    elif pattern == "NEGATIVE":
        x.abs_().neg_()

    return x


def opcheck(label, op, args):

    result = torch.library.opcheck(
        op,
        args,
        test_utils=(
            "test_schema",
            "test_faketensor",
        ),
        raise_exception=True,
    )

    assert all(
        status == "SUCCESS"
        for status in result.values()
    )

    OPCHECKS.append({
        "label": label,
        "result": result,
    })

    print(
        "OPCHECK_PASS",
        label,
        result,
        flush=True,
    )


# ============================================================
# 2. CUTLASS registration and independent
#    integer correctness checks.
# ============================================================

for projection, w, sw in (
    ("GATE_UP", wg, sg),
    ("DOWN", wd, sd),
):

    n, k = w.shape
    m = 17

    x = make_input(
        m, k, 20261125
    )

    aq = torch.empty_like(
        x, dtype=torch.int8
    )

    sx = torch.empty(
        m,
        dtype=torch.float32,
        device=DEVICE,
    )

    a8.quantize_x(
        x, aq, sx
    )

    ref = torch.empty(
        (m, n),
        dtype=torch.int32,
        device=DEVICE,
    )

    a8.run_triton(
        aq, w, sx, sw,
        ref, False,
    )

    rows, cols = a8.sample_coordinates(
        m, n
    )

    sampled = a8.integer_reference(
        aq, w, rows, cols
    )

    assert torch.equal(
        ref[rows, cols],
        sampled,
    )

    for kind in (0, 1):

        out = torch.zeros_like(ref)

        label = (
            f"{projection}_"
            f"{'LARGE' if kind == 0 else 'SMALL'}"
        )

        opcheck(
            label,
            cutlass_op,
            (aq, w, out, kind),
        )

        out.fill_(0x5a5a5a5a)

        cutlass_op(
            aq, w, out, kind
        )

        assert torch.equal(out, ref)

        assert torch.equal(
            out[rows, cols], sampled
        )

        CORE_CHECKS.append({
            "label": label,
            "m": m,
            "n": n,
            "k": k,
            "exact": out.numel(),
            "cpu_samples": len(rows),
        })

        print(
            f"INT32_CORE_PASS {label} "
            f"exact={out.numel()}/{out.numel()} "
            f"cpu_samples={len(rows)}"
        )

    del x, aq, sx, ref, out
    del rows, cols, sampled

torch.cuda.synchronize()


# ============================================================
# 3. V7 operator registration
# ============================================================

x = make_input(
    1, H, 12345
)

mid = torch.zeros(
    (1, I),
    dtype=torch.bfloat16,
    device=DEVICE,
)

out = torch.zeros_like(x)

opcheck(
    "V7_FULL_MLP",
    v7_op,
    (x, wg, sg, wd, sd, mid, out),
)


# ============================================================
# 4. Reject invalid metadata and aliasing
# ============================================================

def reject(label, fn):

    try:

        fn()

    except (RuntimeError, ValueError) as exc:

        GUARDS.append(label)

        print(
            f"GUARD_PASS {label}: {exc}"
        )

        return

    raise AssertionError(
        f"Missing guard: {label}"
    )


reject(
    "V7_OVERLAP",
    lambda: v7_op(
        x, wg, sg, wd, sd,
        mid, x,
    ),
)

reject(
    "V7_DTYPE",
    lambda: v7_op(
        x.float(),
        wg, sg, wd, sd,
        mid, out,
    ),
)

reject(
    "V7_SHAPE",
    lambda: v7_op(
        x[:, :-1].contiguous(),
        wg, sg, wd, sd,
        mid, out,
    ),
)

qa = torch.zeros(
    (2, H),
    dtype=torch.int8,
    device=DEVICE,
)

wrong_out = torch.zeros(
    (2, G),
    dtype=torch.float32,
    device=DEVICE,
)

valid_out = torch.zeros(
    (2, G),
    dtype=torch.int32,
    device=DEVICE,
)

reject(
    "CUTLASS_DTYPE",
    lambda: cutlass_op(
        qa, wg, wrong_out, 1
    ),
)

reject(
    "CUTLASS_KIND",
    lambda: cutlass_op(
        qa, wg, valid_out, 99
    ),
)

del x, mid, out, qa
del wrong_out, valid_out


# ============================================================
# 5. Full MLP correctness and CUDA Graph tests
#
# Reference: validated 08A MLPPlan.
# New path: stateless Custom Operator wrapper.
# ============================================================

def verify(
    m, method, stage, actual, expected
):

    assert actual.shape == (m, H)
    assert actual.dtype == torch.bfloat16

    assert torch.isfinite(
        actual
    ).all().item()

    assert torch.equal(
        actual, expected
    ), (
        "OUTPUT_MISMATCH",
        m, method, stage,
    )

    record = {
        "m": m,
        "method": method,
        "stage": stage,
        "exact": actual.numel(),
        "total": actual.numel(),
    }

    CHECKS.append(record)

    print(
        f"{stage:16s} "
        f"M={m:4d} "
        f"{method:10s} "
        f"exact={actual.numel()}/{actual.numel()} PASS",
        flush=True,
    )


def run_case(m):

    method = dispatcher.select(m)

    print(
        f"\n========== M={m} {method} ==========",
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

        def new_forward(x):

            return hybrid_mlp(
                x, wg, sg, wd, sd,
                method,
            )

        def reference(x):

            y = torch.empty_like(x)

            plan.forward_into(x, y)

            return y

        x1 = make_input(
            m, H, 100 + m
        )

        # Eager: warmup and correctness.

        y1 = new_forward(x1)

        expected1 = reference(x1)

        verify(
            m, method,
            "EAGER",
            y1, expected1,
        )

        stream.synchronize()

        # Capture the stateless wrapper.
        #
        # CUTLASS initialization is intentionally
        # tested inside capture in this new path.

        graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(
            graph, stream=stream
        ):

            captured = new_forward(x1)

        captured.fill_(float("nan"))

        graph.replay()

        stream.synchronize()

        verify(
            m, method,
            "GRAPH",
            captured, expected1,
        )

        # New external input address and new
        # independently allocated output.

        x2 = make_input(
            m, H, 200 + m,
            "NEGATIVE",
        )

        assert (
            x2.data_ptr()
            != x1.data_ptr()
        )

        before = captured.clone()

        y2 = new_forward(x2)

        expected2 = reference(x2)

        assert (
            y2.data_ptr()
            != captured.data_ptr()
        )

        verify(
            m, method,
            "NEW_POINTER",
            y2, expected2,
        )

        assert torch.equal(
            captured, before
        )

        # Change the original captured input.

        for pattern, seed in (
            ("NEGATIVE", 300 + m),
            ("ZERO", 400 + m),
        ):

            x1.copy_(
                make_input(
                    m, H, seed, pattern
                )
            )

            expected = reference(x1)

            captured.fill_(float("nan"))

            graph.replay()

            stream.synchronize()

            verify(
                m, method,
                f"REPLAY_{pattern}",
                captured, expected,
            )

            if pattern == "ZERO":

                assert (
                    torch.count_nonzero(captured)
                    .item() == 0
                )

        x1.copy_(
            make_input(
                m, H, 500 + m
            )
        )

        expected = reference(x1)

        for _ in range(5):

            graph.replay()

        stream.synchronize()

        verify(
            m, method,
            "REPLAY_X5",
            captured, expected,
        )

        # Graph references must be released
        # before releasing the corresponding storage.

        del graph
        del captured

        gc.collect()

        plan.close()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    print(
        f"CASE_PASS M={m}",
        flush=True,
    )


for m in TEST_MS:

    run_case(m)

    gc.collect()

    torch.cuda.empty_cache()


# ============================================================
# 6. Persistent results
# ============================================================

assert len(OPCHECKS) == 5
assert len(CORE_CHECKS) == 4
assert len(GUARDS) == 5
assert len(CHECKS) == 54

stages = (
    "EAGER",
    "GRAPH",
    "NEW_POINTER",
    "REPLAY_NEGATIVE",
    "REPLAY_ZERO",
    "REPLAY_X5",
)

expected = {
    (m, stage)
    for m in TEST_MS
    for stage in stages
}

assert Counter(
    (r["m"], r["stage"])
    for r in CHECKS
) == Counter(expected)

assert all(
    r["exact"] == r["total"]
    for r in CHECKS
)

result = {
    "schemas": [
        str(cutlass_op._schema),
        str(v7_op._schema),
    ],
    "opchecks": OPCHECKS,
    "core_checks": CORE_CHECKS,
    "guards": GUARDS,
    "full_mlp_checks": CHECKS,
    "tested_m": TEST_MS,
}

Path("custom_op_results.json").write_text(
    json.dumps(result, indent=2)
)

print("\n========== CUSTOM OP SUMMARY ==========")

print("Registered operators:", 2)
print("Operator check groups:", len(OPCHECKS))
print("INT32 core checks:", len(CORE_CHECKS))
print("Invalid input guards:", len(GUARDS))
print("Full MLP validations:", len(CHECKS))
print("CUDA Graph shape cases:", len(TEST_MS))

print(
    "Verified full MLP output elements:",
    sum(r["total"] for r in CHECKS),
)

print("Schema mutation verification: PASS")
print("FakeTensor verification: PASS")
print("CUDA Graph replay: PASS")
print("Stateless wrapper correctness: PASS")

print("KERNEL01_08B_WORKLOAD_PASS")

