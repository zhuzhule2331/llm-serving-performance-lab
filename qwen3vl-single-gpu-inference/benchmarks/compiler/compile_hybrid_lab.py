
import csv
import gc
import json
import math
import statistics as st
import time

from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch._dynamo
import torch._inductor.config

from torch._dynamo.backends.registry import (
    lookup_backend,
)

import w8a8_common as a8

from hybrid_ops import (
    hybrid_mlp,
    H, I, G, DEVICE,
)

from hybrid_runtime import (
    Dispatcher,
    MLPWeights,
    MLPPlan,
)

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

# No silent eager fallback.
torch._dynamo.config.suppress_errors = False

# External CUDA Graph capture will be tested explicitly.
# Avoid mixing it with Inductor-managed CUDA Graphs.
torch._inductor.config.triton.cudagraphs = False

dispatcher = Dispatcher()

GROUPS = {
    "A16_V7": (1,),
    "A8_SS": (2, 4, 8, 96),
    "A8_TS": (16, 32, 64),
    "A8_LS": (128,),
    "A8_LL": (256,),
    "A8_TT": (3, 12, 192, 512, 2048),
}

BENCH_MS = (1, 2, 16, 128, 256, 512)

ROUNDS = 4
BATCHES = 20
REPEATS = 5
HOST_CALLS = 20

BENCH_METHODS = (
    "PLAN",
    "EAGER",
    "COMPILED",
)

MODES = (
    "DENSE",
    "PACED",
)

AOT_CHECKS = []
COMPILE_CHECKS = []
COMPILE_EVENTS = []
GRAPH_CHECKS = []
RAW = []
HOST_RAW = []

Path("fx_graphs").mkdir(exist_ok=True)

for method, sizes in GROUPS.items():

    for m in sizes:

        assert dispatcher.select(m) == method

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("Inductor CUDA Graphs:", 
      torch._inductor.config.triton.cudagraphs)

print("========== LOAD REAL WEIGHTS ==========")

wbf, wg, sg = a8.load_projection("GATE_UP")
del wbf

wbf, wd, sd = a8.load_projection("DOWN")
del wbf

weights = MLPWeights(wg, sg, wd, sd)

# Only M is intended to vary in this experiment.
# Model weight dimensions remain fixed.
for tensor in (wg, sg, wd, sd):

    torch._dynamo.mark_static(tensor)

torch.cuda.synchronize()

print("WEIGHTS_READY")


# ============================================================
# 1. General helpers
# ============================================================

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

    # K remains static; M may be symbolic.
    torch._dynamo.mark_static(x, 1)

    return x


def relative_l2(a, b):

    a = a.float()
    b = b.float()

    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b)
          .clamp_min(1e-12)
    ).item()


def verify(actual, expected, label):

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype

    assert torch.isfinite(actual).all().item()

    exact = int(
        (actual == expected).sum().item()
    )

    if exact != actual.numel():

        error = relative_l2(actual, expected)

        max_abs = (
            actual.float() - expected.float()
        ).abs().max().item()

        print(
            "NUMERICAL_MISMATCH",
            label,
            "exact=", exact,
            "total=", actual.numel(),
            "rel_l2=", error,
            "max_abs=", max_abs,
            flush=True,
        )

        raise AssertionError(label)

    return {
        "exact": exact,
        "total": actual.numel(),
    }


def persist_progress():

    Path("compile_progress.json").write_text(
        json.dumps({
            "aot_checks": AOT_CHECKS,
            "compile_checks": COMPILE_CHECKS,
            "compile_events": COMPILE_EVENTS,
            "graph_checks": GRAPH_CHECKS,
            "gpu_records": len(RAW),
            "host_records": len(HOST_RAW),
        }, indent=2)
    )


# ============================================================
# 2. AOT Dispatch opcheck
# ============================================================

def run_opcheck(label, op, args):

    print(
        "AOT_OPCHECK_BEGIN",
        label,
        flush=True,
    )

    result = torch.library.opcheck(
        op,
        args,
        test_utils=(
            "test_aot_dispatch_dynamic",
        ),
        raise_exception=True,
    )

    assert result == {
        "test_aot_dispatch_dynamic":
            "SUCCESS"
    }

    AOT_CHECKS.append({
        "label": label,
        "result": result,
    })

    persist_progress()

    print(
        "AOT_OPCHECK_PASS",
        label,
        result,
        flush=True,
    )


print("\n========== AOT OPERATOR CONTRACT ==========")

cutlass_op = (
    torch.ops.hybrid_mlp
    .cutlass_i32_out.default
)

v7_op = (
    torch.ops.hybrid_mlp
    .v7_mlp_out.default
)

for projection, w in (
    ("GATE_UP", wg),
    ("DOWN", wd),
):

    n, k = w.shape

    x = make_input(
        17, k, 12345
    )

    q = torch.empty_like(
        x, dtype=torch.int8
    )

    sx = torch.empty(
        17,
        dtype=torch.float32,
        device=DEVICE,
    )

    a8.quantize_x(x, q, sx)

    out = torch.zeros(
        (17, n),
        dtype=torch.int32,
        device=DEVICE,
    )

    for kind in (0, 1):

        run_opcheck(
            projection
            + ("_LARGE" if kind == 0 else "_SMALL"),
            cutlass_op,
            (q, w, out, kind),
        )

    del x, q, sx, out

x = make_input(1, H, 12345)

mid = torch.zeros(
    (1, I),
    dtype=torch.bfloat16,
    device=DEVICE,
)

out = torch.zeros_like(x)

run_opcheck(
    "V7_FULL_MLP",
    v7_op,
    (x, wg, sg, wd, sd, mid, out),
)

del x, mid, out

torch.cuda.synchronize()

assert len(AOT_CHECKS) == 5

print("AOT_CONTRACT_ALL_PASS")


# ============================================================
# 3. Counting backend
#
# Count actual Dynamo backend invocations.
# Save each FX graph before handing it to the real compiler.
# ============================================================

class CountingBackend:

    def __init__(self, name, method):

        self.name = name
        self.method = method

        self.backend = lookup_backend(name)

        self.count = 0

    def __call__(self, gm, example_inputs):

        self.count += 1

        tag = (
            f"{self.name}_{self.method}"
            f"_graph{self.count}"
        )

        path = Path("fx_graphs") / (
            tag + ".txt"
        )

        path.write_text(
            str(gm.graph)
            + "\n\n"
            + gm.code
        )

        print(
            "COMPILER_INVOCATION",
            tag,
            flush=True,
        )

        start = time.perf_counter()

        compiled = self.backend(
            gm, example_inputs
        )

        seconds = time.perf_counter() - start

        COMPILE_EVENTS.append({
            "backend": self.name,
            "method": self.method,
            "graph": self.count,
            "backend_compile_seconds": seconds,
            "fx_path": str(path),
        })

        print(
            "COMPILER_COMPLETE",
            tag,
            f"seconds={seconds:.3f}",
            flush=True,
        )

        return compiled


def make_forward(method):

    def forward(x):

        return hybrid_mlp(
            x, wg, sg, wd, sd, method
        )

    return forward


# ============================================================
# 4. CUDA Graph helpers
# ============================================================

def capture(fn, x, stream):

    for _ in range(3):

        warm = fn(x)

    stream.synchronize()

    del warm

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(
        graph,
        stream=stream,
    ):

        for _ in range(REPEATS):

            result = fn(x)

    graph.replay()

    stream.synchronize()

    return graph, result


def add_graph_check(
    m, method, stage,
    actual, reference,
):

    result = verify(
        actual,
        reference,
        (m, method, stage),
    )

    GRAPH_CHECKS.append({
        "m": m,
        "method": method,
        "stage": stage,
        **result,
    })

    print(
        f"COMPILED_GRAPH_PASS "
        f"M={m} {method} {stage} "
        f"exact={result['exact']}"
        f"/{result['total']}",
        flush=True,
    )


# ============================================================
# 5. Runtime performance
#
# Host: measure time until all Python submissions return.
# GPU: external CUDA Graph with 5 full MLP calls.
# ============================================================

def benchmark(
    m,
    method,
    eager,
    compiled,
    x,
    compiled_graph,
    stream,
):

    plan = MLPPlan(
        weights,
        dispatcher,
        m,
        method=method,
    )

    plan_out = torch.empty_like(x)

    def plan_forward(x):

        return plan.forward_into(
            x, plan_out
        )

    funcs = {
        "PLAN": plan_forward,
        "EAGER": eager,
        "COMPILED": compiled,
    }

    ref = eager(x)

    plan_graph, plan_result = capture(
        plan_forward,
        x,
        stream,
    )

    eager_graph, eager_result = capture(
        eager,
        x,
        stream,
    )

    verify(
        plan_result, ref,
        (m, "PLAN_CAPTURE"),
    )

    verify(
        eager_result, ref,
        (m, "EAGER_CAPTURE"),
    )

    graphs = {
        "PLAN": plan_graph,
        "EAGER": eager_graph,
        "COMPILED": compiled_graph,
    }

    start = torch.cuda.Event(
        enable_timing=True
    )

    stop = torch.cuda.Event(
        enable_timing=True
    )

    print(
        f"\n========== BENCH M={m} {method} ==========",
        flush=True,
    )

    for r in range(1, ROUNDS + 1):

        order = list(BENCH_METHODS)

        shift = (r - 1) % len(order)

        order = (
            order[shift:]
            + order[:shift]
        )

        if r % 2 == 0:

            order.reverse()

        # ------------------------------
        # Host submission benchmark
        # ------------------------------

        for name in order:

            fn = funcs[name]

            last = fn(x)

            stream.synchronize()

            t0 = time.perf_counter_ns()

            for _ in range(HOST_CALLS):

                last = fn(x)

            t1 = time.perf_counter_ns()

            stream.synchronize()

            t2 = time.perf_counter_ns()

            verify(
                last, ref,
                (m, name, "HOST_BENCH"),
            )

            enqueue_us = (
                (t1 - t0)
                / HOST_CALLS
                / 1000
            )

            completion_us = (
                (t2 - t0)
                / HOST_CALLS
                / 1000
            )

            HOST_RAW.append({
                "m": m,
                "method": method,
                "runtime": name,
                "round": r,
                "calls": HOST_CALLS,
                "enqueue_us": enqueue_us,
                "completion_us": completion_us,
            })

            print(
                f"HOST M={m:4d} R{r} "
                f"{name:9s} "
                f"enqueue={enqueue_us:.3f} us "
                f"completion={completion_us:.3f} us",
                flush=True,
            )

            del last

        # ------------------------------
        # External CUDA Graph timing
        # ------------------------------

        modes = (
            MODES
            if r % 2
            else MODES[::-1]
        )

        for name in order:

            for mode in modes:

                stream.synchronize()

                time.sleep(0.2)

                times = []

                for b in range(1, BATCHES + 1):

                    start.record(stream)

                    graphs[name].replay()

                    stop.record(stream)

                    stop.synchronize()

                    us = (
                        start.elapsed_time(stop)
                        * 1000
                        / REPEATS
                    )

                    assert math.isfinite(us)
                    assert us > 0

                    times.append(us)

                    RAW.append({
                        "m": m,
                        "method": method,
                        "runtime": name,
                        "mode": mode,
                        "round": r,
                        "batch": b,
                        "us": us,
                    })

                    if mode == "PACED":

                        time.sleep(0.01)

                print(
                    f"GPU M={m:4d} R{r} "
                    f"{mode:5s} {name:9s} "
                    f"time={st.median(times):.3f} us",
                    flush=True,
                )

        persist_progress()

    stream.synchronize()

    graphs.clear()

    del plan_graph, plan_result
    del eager_graph, eager_result

    funcs.clear()

    del plan_forward

    gc.collect()

    plan.close()


# ============================================================
# 6. Fullgraph compilation and dynamic shapes
# ============================================================

def run_compile_group(
    backend_name,
    method,
    shapes,
):

    # Each method receives a separate compiled callable.
    # Reset only when no previous group graph is alive.
    torch._dynamo.reset()

    eager = make_forward(method)

    backend = CountingBackend(
        backend_name,
        method,
    )

    compiled = torch.compile(
        eager,
        backend=backend,
        fullgraph=True,
        dynamic=(method != "A16_V7"),
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    print(
        f"\n========== COMPILE GROUP ==========\n"
        f"backend={backend_name} "
        f"method={method} "
        f"shapes={shapes}",
        flush=True,
    )

    with torch.cuda.stream(stream):

        for m in shapes:

            x1 = make_input(
                m, H, 100 + m
            )

            ref1 = eager(x1)

            stream.synchronize()

            before = backend.count

            # First call for this shape.
            # May include compile + initial execution.

            t0 = time.perf_counter()

            y1 = compiled(x1)

            stream.synchronize()

            first_call = (
                time.perf_counter() - t0
            )

            result = verify(
                y1, ref1,
                (backend_name, method, m, "RANDOM"),
            )

            after = backend.count

            COMPILE_CHECKS.append({
                "backend": backend_name,
                "method": method,
                "m": m,
                "stage": "RANDOM",
                "new_backend_invocations":
                    after - before,
                "total_backend_invocations":
                    after,
                "first_call_seconds":
                    first_call,
                **result,
            })

            print(
                f"FULLGRAPH_PASS "
                f"{backend_name} {method} M={m} "
                f"new_graphs={after-before} "
                f"total_graphs={after} "
                f"first_call={first_call:.3f}s",
                flush=True,
            )

            # New external pointer.

            x2 = make_input(
                m, H, 200 + m,
                "NEGATIVE",
            )

            assert (
                x1.data_ptr()
                != x2.data_ptr()
            )

            saved_y1 = y1.clone()

            ref2 = eager(x2)

            y2 = compiled(x2)

            stream.synchronize()

            result = verify(
                y2, ref2,
                (backend_name, method, m, "NEW_POINTER"),
            )

            assert torch.equal(
                y1, saved_y1
            )

            assert (
                y1.data_ptr()
                != y2.data_ptr()
            )

            COMPILE_CHECKS.append({
                "backend": backend_name,
                "method": method,
                "m": m,
                "stage": "NEW_POINTER",
                **result,
            })

            persist_progress()

            if backend_name == "inductor":

                # External CUDA Graph capture must
                # not trigger new compilation.

                count_before_capture = backend.count

                graph, captured = capture(
                    compiled,
                    x1,
                    stream,
                )

                assert (
                    backend.count
                    == count_before_capture
                ), "Compilation during graph capture"

                add_graph_check(
                    m, method,
                    "RANDOM",
                    captured, ref1,
                )

                # Replay on the same captured input
                # pointer, with different values.

                for pattern, seed in (
                    ("NEGATIVE", 300 + m),
                    ("ZERO", 400 + m),
                ):

                    x1.copy_(
                        make_input(
                            m, H, seed,
                            pattern,
                        )
                    )

                    ref = eager(x1)

                    captured.fill_(float("nan"))

                    graph.replay()

                    stream.synchronize()

                    add_graph_check(
                        m, method,
                        pattern,
                        captured, ref,
                    )

                    if pattern == "ZERO":

                        assert (
                            torch.count_nonzero(
                                captured
                            ).item() == 0
                        )

                # Restore a new random input before
                # performance measurement.

                x1.copy_(
                    make_input(
                        m, H, 500 + m
                    )
                )

                ref = eager(x1)

                for _ in range(5):

                    graph.replay()

                stream.synchronize()

                add_graph_check(
                    m, method,
                    "REPLAY_X5",
                    captured, ref,
                )

                if m in BENCH_MS:

                    benchmark(
                        m,
                        method,
                        eager,
                        compiled,
                        x1,
                        graph,
                        stream,
                    )

                    assert (
                        backend.count
                        == count_before_capture
                    ), "Unexpected benchmark recompilation"

                stream.synchronize()

                del graph, captured, ref

            del x1, x2
            del y1, y2
            del ref1, ref2, saved_y1

            gc.collect()

            persist_progress()

        stream.synchronize()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    print(
        "COMPILE_GROUP_PASS",
        backend_name,
        method,
        "shapes=", len(shapes),
        "backend_invocations=", backend.count,
        flush=True,
    )

    del compiled, eager

    gc.collect()

    torch._dynamo.reset()

    torch.cuda.empty_cache()


# ============================================================
# 7. AOT Eager stage
#
# First two shapes per backend family.
# ============================================================

print("\n========== AOT EAGER STAGE ==========")

for method, shapes in GROUPS.items():

    run_compile_group(
        "aot_eager",
        method,
        shapes[:2],
    )

print("AOT_EAGER_ALL_PASS")


# ============================================================
# 8. Inductor stage
#
# All 15 shapes, including unseen M and M=2048.
# ============================================================

print("\n========== INDUCTOR STAGE ==========")

for method, shapes in GROUPS.items():

    run_compile_group(
        "inductor",
        method,
        shapes,
    )

print("INDUCTOR_ALL_PASS")


# ============================================================
# 9. Exact record verification
# ============================================================

expected_compile = {

    (backend, method, m, stage)

    for backend in ("aot_eager", "inductor")

    for method, shapes in GROUPS.items()

    for m in (
        shapes[:2]
        if backend == "aot_eager"
        else shapes
    )

    for stage in (
        "RANDOM",
        "NEW_POINTER",
    )
}

assert Counter(

    (
        r["backend"],
        r["method"],
        r["m"],
        r["stage"],
    )

    for r in COMPILE_CHECKS

) == Counter(expected_compile)

expected_graph = {

    (m, method, stage)

    for method, shapes in GROUPS.items()

    for m in shapes

    for stage in (
        "RANDOM",
        "NEGATIVE",
        "ZERO",
        "REPLAY_X5",
    )
}

assert Counter(

    (
        r["m"],
        r["method"],
        r["stage"],
    )

    for r in GRAPH_CHECKS

) == Counter(expected_graph)

assert len(AOT_CHECKS) == 5
assert len(COMPILE_CHECKS) == 48
assert len(GRAPH_CHECKS) == 60

assert all(

    r["exact"] == r["total"]

    for r in (
        COMPILE_CHECKS + GRAPH_CHECKS
    )
)

expected_raw = {

    (m, runtime, mode, r, b)

    for m in BENCH_MS

    for runtime in BENCH_METHODS

    for mode in MODES

    for r in range(1, ROUNDS + 1)

    for b in range(1, BATCHES + 1)
}

assert Counter(

    (
        r["m"],
        r["runtime"],
        r["mode"],
        r["round"],
        r["batch"],
    )

    for r in RAW

) == Counter(expected_raw)

assert len(RAW) == 2880

assert Counter(

    (
        r["m"],
        r["runtime"],
        r["round"],
    )

    for r in HOST_RAW

) == Counter({

    (m, runtime, r)

    for m in BENCH_MS

    for runtime in BENCH_METHODS

    for r in range(1, ROUNDS + 1)
})

assert len(HOST_RAW) == 72


def write_csv(path, rows):

    with open(
        path, "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()

        writer.writerows(rows)

    with open(path) as f:

        saved = list(csv.DictReader(f))

    assert len(saved) == len(rows)

    for a, b in zip(saved, rows):

        assert all(
            a[k] == str(b[k])
            for k in b
        )


write_csv(
    "compile_gpu_raw.csv", RAW
)

write_csv(
    "compile_host_raw.csv", HOST_RAW
)


# ============================================================
# 10. Compilation reuse summary
# ============================================================

print("\n========== COMPILATION SUMMARY ==========")

for backend in ("aot_eager", "inductor"):

    for method in GROUPS:

        records = [

            r for r in COMPILE_EVENTS

            if r["backend"] == backend
            and r["method"] == method
        ]

        assert records

        print(
            f"{backend:10s} "
            f"{method:10s} "
            f"backend_invocations={len(records)} "
            f"compile_seconds="
            f"{sum(r['backend_compile_seconds'] for r in records):.3f}"
        )


# ============================================================
# 11. GPU timing summary
# ============================================================

groups = defaultdict(list)

for r in RAW:

    groups[
        r["m"],
        r["runtime"],
        r["mode"],
        r["round"],
    ].append(r["us"])

GPU_SUMMARY = []

print("\n========== GPU RUNTIME SUMMARY ==========")

for m in BENCH_MS:

    for mode in MODES:

        phase = {

            runtime: [

                st.median(groups[
                    m, runtime, mode, r
                ])

                for r in range(
                    1, ROUNDS + 1
                )
            ]

            for runtime in BENCH_METHODS
        }

        for runtime in BENCH_METHODS:

            values = phase[runtime]

            ratios = [

                a / b

                for a, b in zip(
                    phase["PLAN"],
                    values,
                )
            ]

            record = {
                "m": m,
                "method": dispatcher.select(m),
                "mode": mode,
                "runtime": runtime,
                "median_us": st.median(values),
                "phase_cv_percent":
                    100 * st.pstdev(values)
                    / st.mean(values),
                "paired_vs_plan": st.median(ratios),
                "wins_vs_plan": sum(
                    v > 1 for v in ratios
                ),
            }

            GPU_SUMMARY.append(record)

            print(
                f"M={m:4d} {mode:5s} "
                f"{runtime:9s} "
                f"time={record['median_us']:9.3f} us "
                f"CV={record['phase_cv_percent']:.3f}% "
                f"vs_PLAN={record['paired_vs_plan']:.4f}x "
                f"wins={record['wins_vs_plan']}/4"
            )


# ============================================================
# 12. Host submission summary
# ============================================================

HOST_SUMMARY = []

print("\n========== HOST RUNTIME SUMMARY ==========")

for m in BENCH_MS:

    for runtime in BENCH_METHODS:

        records = [

            r for r in HOST_RAW

            if r["m"] == m
            and r["runtime"] == runtime
        ]

        assert len(records) == ROUNDS

        record = {
            "m": m,
            "runtime": runtime,
            "enqueue_us": st.median(
                r["enqueue_us"]
                for r in records
            ),
            "completion_us": st.median(
                r["completion_us"]
                for r in records
            ),
        }

        HOST_SUMMARY.append(record)

        print(
            f"M={m:4d} {runtime:9s} "
            f"enqueue={record['enqueue_us']:.3f} us "
            f"completion={record['completion_us']:.3f} us"
        )

assert len(GPU_SUMMARY) == 36
assert len(HOST_SUMMARY) == 18

Path("compile_results.json").write_text(
    json.dumps({
        "aot_checks": AOT_CHECKS,
        "compile_checks": COMPILE_CHECKS,
        "compile_events": COMPILE_EVENTS,
        "graph_checks": GRAPH_CHECKS,
        "gpu_summary": GPU_SUMMARY,
        "host_summary": HOST_SUMMARY,
        "gpu_raw_records": len(RAW),
        "host_raw_records": len(HOST_RAW),
        "timed_graph_mlp_calls":
            len(RAW) * REPEATS,
        "host_timed_mlp_calls":
            len(HOST_RAW) * HOST_CALLS,
    }, indent=2)
)

print("\n========== FINAL COMPILE SUMMARY ==========")

print("AOT operator checks:", len(AOT_CHECKS))
print("Fullgraph checks:", len(COMPILE_CHECKS))
print("Compiled graph checks:", len(GRAPH_CHECKS))
print("GPU timing records:", len(RAW))
print("Host timing records:", len(HOST_RAW))
print("Timed graph MLP calls:", len(RAW) * REPEATS)
print("Timed host MLP calls:", len(HOST_RAW) * HOST_CALLS)

print("KERNEL01_08C_WORKLOAD_PASS")

