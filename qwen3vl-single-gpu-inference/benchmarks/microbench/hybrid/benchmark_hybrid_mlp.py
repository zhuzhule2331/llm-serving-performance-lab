
import csv
import gc
import itertools
import json
import math
import statistics as st
import time

from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

import w8a8_common as a8

from backend_common import triton_backend

from profile_common import (
    v6_backend,
    launch_c,
)

from fusion_backend import (
    fused_gate_up,
    swiglu_cuda,
)

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

DEVICE = torch.device("cuda:0")

MS = (
    1, 2, 4, 8, 16, 32,
    64, 96, 128, 192, 256,
)

LOW_MS = (1, 2, 4, 8)

ROUNDS = 4
BATCHES = 20
NODES = 5

H = 4096
I = 12288
G = 2 * I

MODES = ("DENSE", "PACED")

A8_METHODS = tuple(
    "A8_" + g + d
    for g, d in itertools.product(
        "TSL", repeat=2
    )
)

A16_METHODS = (
    "A16_TRITON",
    "A16_CUDA_ACT",
    "A16_V7",
)

RAW = []
CHECKS = []
INTEGER_CHECKS = []

FIELDS = (
    "m", "mode", "method",
    "round", "batch", "us",
)


def methods_for(m):

    return (
        ("BF16",)
        + A8_METHODS
        + (A16_METHODS if m in LOW_MS else ())
    )


def median(values):

    return st.median(values)


def cv(values):

    return (
        100 * st.pstdev(values)
        / st.mean(values)
    )


def rel_l2(a, b):

    a = a.float()
    b = b.float()

    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b)
          .clamp_min(1e-12)
    ).item()


def empty(shape, dtype):

    return torch.empty(
        shape,
        dtype=dtype,
        device=DEVICE,
    )


# ============================================================
# 1. Load the exact real model weights
# ============================================================

print("========== LOAD REAL WEIGHTS ==========")

wgb_cpu, wgq, wgs = a8.load_projection(
    "GATE_UP"
)

wdb_cpu, wdq, wds = a8.load_projection(
    "DOWN"
)

wgb = wgb_cpu.to(DEVICE).contiguous()
wdb = wdb_cpu.to(DEVICE).contiguous()

del wgb_cpu, wdb_cpu

assert wgq.shape == (G, H)
assert wdq.shape == (H, I)

assert wgb.shape == (G, H)
assert wdb.shape == (H, I)

torch.cuda.synchronize()

print("REAL_MLP_WEIGHTS_PASS")


# ============================================================
# 2. CUDA Graph capture
# ============================================================

def capture(fn, stream):

    for _ in range(3):
        fn()

    stream.synchronize()

    graph = torch.cuda.CUDAGraph()

    with torch.cuda.graph(
        graph, stream=stream
    ):

        for _ in range(NODES):
            fn()

    graph.replay()

    stream.synchronize()

    return graph


# ============================================================
# 3. Full MLP for each token count
# ============================================================

def run_case(m, writer, raw_file):

    methods = methods_for(m)

    print(
        f"\n========== MLP M={m} ==========",
        flush=True,
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        # All graph paths share preallocated buffers.
        # Graphs are replayed sequentially, never concurrently.

        x = empty((m, H), torch.bfloat16)

        gu = empty((m, G), torch.bfloat16)
        mid = empty((m, I), torch.bfloat16)
        y = empty((m, H), torch.bfloat16)

        xq = empty((m, H), torch.int8)
        xs = empty((m,), torch.float32)

        mq = empty((m, I), torch.int8)
        ms = empty((m,), torch.float32)

        gd = empty((m, G), torch.int32)
        dd = empty((m, H), torch.int32)

        runners = {}

        for code, name in (
            ("S", "CUTLASS_SMALL"),
            ("L", "CUTLASS_LARGE"),
        ):

            runners["G", code] = a8.CutlassRunner(
                name, xq, wgq, gd
            )

            runners["D", code] = a8.CutlassRunner(
                name, mq, wdq, dd
            )


        # ====================================================
        # 4. Input patterns
        # ====================================================

        def fill_input(pattern, seed):

            gen = torch.Generator(
                device=DEVICE
            ).manual_seed(seed)

            x.copy_(
                torch.randn(
                    x.shape,
                    generator=gen,
                    dtype=torch.bfloat16,
                    device=DEVICE,
                )
            )

            if pattern == "ZERO":
                x.zero_()

            elif pattern == "NEGATIVE":
                x.abs_().neg_()

            elif pattern != "RANDOM":
                raise ValueError(pattern)


        def activation():

            # Preserve BF16 SiLU intermediate
            # and BF16 multiplication semantics.

            torch.mul(
                F.silu(gu[:, :I]),
                gu[:, I:],
                out=mid,
            )


        # ====================================================
        # 5. BF16 reference MLP
        # ====================================================

        def bf16_mlp():

            torch.mm(
                x, wgb.T,
                out=gu,
            )

            activation()

            torch.mm(
                mid, wdb.T,
                out=y,
            )


        # ====================================================
        # 6. W8A8 projection dispatch
        # ====================================================

        def a8_linear(case, code):

            if case == "G":

                source = x
                aq, sx = xq, xs
                wq, sw = wgq, wgs
                d, out = gd, gu

            else:

                source = mid
                aq, sx = mq, ms
                wq, sw = wdq, wds
                d, out = dd, y

            a8.quantize_x(
                source, aq, sx
            )

            if code == "T":

                a8.run_triton(
                    aq, wq,
                    sx, sw,
                    out, True,
                )

            else:

                runners[case, code].run()

                a8.epilogue(
                    d, sx, sw, out
                )


        def a8_mlp(gate_code, down_code):

            a8_linear("G", gate_code)

            activation()

            a8_linear("D", down_code)


        # ====================================================
        # 7. Previously validated W8A16 paths
        #
        # For M>1 these execute repeated single-token
        # GEMV kernels. They are NOT batched GEMV kernels.
        # ====================================================

        def cuda_w2(a, q, s, out):

            return v6_backend(
                a, q, s, out,
                2,
                launcher=launch_c,
            )


        def a16_mlp(method):

            if method == "A16_TRITON":

                for row in range(m):

                    triton_backend(
                        x[row:row+1],
                        wgq, wgs,
                        gu[row],
                    )

                activation()

                for row in range(m):

                    triton_backend(
                        mid[row:row+1],
                        wdq, wds,
                        y[row],
                    )

            elif method == "A16_CUDA_ACT":

                for row in range(m):

                    cuda_w2(
                        x[row:row+1],
                        wgq, wgs,
                        gu[row],
                    )

                    swiglu_cuda(
                        gu[row],
                        mid[row:row+1],
                    )

                    cuda_w2(
                        mid[row:row+1],
                        wdq, wds,
                        y[row],
                    )

            elif method == "A16_V7":

                for row in range(m):

                    fused_gate_up(
                        x[row:row+1],
                        wgq, wgs,
                        mid[row:row+1],
                    )

                    cuda_w2(
                        mid[row:row+1],
                        wdq, wds,
                        y[row],
                    )

            else:

                raise ValueError(method)


        def run(method):

            if method == "BF16":

                bf16_mlp()

            elif method.startswith("A8_"):

                a8_mlp(
                    method[-2],
                    method[-1],
                )

            elif method.startswith("A16_"):

                a16_mlp(method)

            else:

                raise ValueError(method)


        # ====================================================
        # 8. Compile and capture all paths
        # ====================================================

        fill_input("RANDOM", 100 + m)

        graphs = {}

        for method in methods:

            print(
                "CAPTURE",
                m, method,
                flush=True,
            )

            graphs[method] = capture(
                lambda method=method: run(method),
                stream,
            )

        assert len(graphs) == len(methods)

        print(
            f"GRAPH_CAPTURE_PASS "
            f"M={m} count={len(graphs)}"
        )


        # ====================================================
        # 9. Independent INT64 reference for actual
        #    MLP activations, including newly tested M.
        # ====================================================

        def audit_integer(case, pattern):

            if case == "G":

                aq, sx = xq, xs
                wq, sw = wgq, wgs
                d = gd

            else:

                aq, sx = mq, ms
                wq, sw = wdq, wds
                d = dd

            rows, cols = a8.sample_coordinates(
                m, wq.shape[0]
            )

            ref = a8.integer_reference(
                aq, wq, rows, cols
            )

            a8.run_triton(
                aq, wq,
                sx, sw,
                d, False,
            )

            assert torch.equal(
                d[rows, cols], ref
            )

            baseline = d.clone()

            for code in ("S", "L"):

                d.fill_(0x5a5a5a5a)

                runners[case, code].run()

                assert torch.equal(
                    d, baseline
                ), (m, case, pattern, code)

            INTEGER_CHECKS.append({
                "m": m,
                "projection": case,
                "pattern": pattern,
                "cpu_samples": len(rows),
                "cross_backend_exact": d.numel(),
            })

            print(
                f"INT32_AUDIT M={m} "
                f"{case} {pattern} "
                f"samples={len(rows)} "
                f"full={d.numel()} PASS"
            )


        # ====================================================
        # 10. Correctness and quantization error
        # ====================================================

        def validate(pattern, seed):

            fill_input(pattern, seed)

            # Independent BF16 MLP output.
            run("BF16")

            bf_ref = y.clone()

            # Same W8A8 calculation semantics.
            run("A8_TT")

            a8_ref = y.clone()

            # These are the actual quantized activations
            # used by the complete MLP, not random INT8
            # matrices generated independently.

            audit_integer("G", pattern)
            audit_integer("D", pattern)

            a16_ref = None

            if m in LOW_MS:

                run("A16_TRITON")

                a16_ref = y.clone()

            for method in methods:

                y.fill_(float("nan"))

                run(method)

                eager = y.clone()

                y.fill_(float("nan"))

                graphs[method].replay()

                stream.synchronize()

                assert torch.isfinite(
                    y
                ).all().item()

                assert torch.equal(
                    y, eager
                ), (
                    "EAGER_GRAPH_MISMATCH",
                    m, method, pattern,
                )

                if method.startswith("A8_"):

                    family_ref = a8_ref

                    assert torch.equal(
                        y, family_ref
                    ), (
                        "W8A8_EXACT_MISMATCH",
                        m, method, pattern,
                    )

                elif method.startswith("A16_"):

                    family_ref = a16_ref

                    assert rel_l2(
                        y, family_ref
                    ) <= 0.005

                else:

                    family_ref = bf_ref

                if pattern == "ZERO":

                    assert torch.count_nonzero(
                        y
                    ).item() == 0

                family_error = rel_l2(
                    y, family_ref
                )

                bf16_error = rel_l2(
                    y, bf_ref
                )

                assert math.isfinite(
                    bf16_error
                )

                exact = int(
                    (y == family_ref)
                    .sum().item()
                )

                record = {
                    "m": m,
                    "method": method,
                    "pattern": pattern,
                    "family_rel_l2": family_error,
                    "bf16_rel_l2": bf16_error,
                    "exact": exact,
                    "total": y.numel(),
                }

                CHECKS.append(record)

                print(
                    f"{pattern:8s} "
                    f"M={m:3d} "
                    f"{method:14s} "
                    f"family_L2={family_error:.9f} "
                    f"BF16_L2={bf16_error:.6f} "
                    f"exact={exact}/{y.numel()} PASS",
                    flush=True,
                )


        validate("RANDOM", 200 + m)

        validate("ZERO", 300 + m)

        fill_input("RANDOM", 400 + m)

        stream.synchronize()


        # ====================================================
        # 11. Complete MLP timing
        # ====================================================

        start = torch.cuda.Event(
            enable_timing=True
        )

        stop = torch.cuda.Event(
            enable_timing=True
        )

        for r in range(1, ROUNDS + 1):

            order = list(methods)

            shift = (r - 1) % len(order)

            order = order[shift:] + order[:shift]

            # Reverse part of the ordering to reduce
            # systematic early/late position bias.

            if r % 2 == 0:
                order.reverse()

            modes = (
                MODES
                if r % 2
                else MODES[::-1]
            )

            for method in order:

                for mode in modes:

                    stream.synchronize()

                    time.sleep(0.2)

                    times = []

                    for b in range(
                        1, BATCHES + 1
                    ):

                        start.record(stream)

                        graphs[method].replay()

                        stop.record(stream)

                        stop.synchronize()

                        us = (
                            start.elapsed_time(stop)
                            * 1000 / NODES
                        )

                        assert (
                            math.isfinite(us)
                            and us > 0
                        )

                        times.append(us)

                        row = {
                            "m": m,
                            "mode": mode,
                            "method": method,
                            "round": r,
                            "batch": b,
                            "us": us,
                        }

                        RAW.append(row)

                        writer.writerow(row)

                        if mode == "PACED":

                            time.sleep(0.01)

                    raw_file.flush()

                    print(
                        f"M={m:3d} R{r} "
                        f"{mode:5s} "
                        f"{method:14s} "
                        f"MLP={median(times):9.3f} us "
                        f"CV={cv(times):.3f}%",
                        flush=True,
                    )

        validate("NEGATIVE", 500 + m)

        stream.synchronize()

        graphs.clear()

        gc.collect()

        for runner in runners.values():

            runner.close()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    print(f"CASE_PASS M={m}", flush=True)


# ============================================================
# 12. Main benchmark
# ============================================================

with open(
    "hybrid_mlp_raw.csv",
    "w",
    newline="",
) as raw_file:

    writer = csv.DictWriter(
        raw_file,
        fieldnames=FIELDS,
    )

    writer.writeheader()

    for m in MS:

        run_case(
            m, writer, raw_file
        )

        gc.collect()

        torch.cuda.empty_cache()


# ============================================================
# 13. Strict persistent record verification
# ============================================================

expected = {
    (m, mode, method, r, b)

    for m in MS
    for mode in MODES
    for method in methods_for(m)
    for r in range(1, ROUNDS + 1)
    for b in range(1, BATCHES + 1)
}

actual = Counter(
    (
        row["m"],
        row["mode"],
        row["method"],
        row["round"],
        row["batch"],
    )
    for row in RAW
)

assert set(actual) == expected
assert all(v == 1 for v in actual.values())

assert len(RAW) == 19520

with open("hybrid_mlp_raw.csv") as f:

    persisted = list(csv.DictReader(f))

assert len(persisted) == len(RAW)

for saved, original in zip(
    persisted, RAW
):

    for key in FIELDS:

        assert saved[key] == str(
            original[key]
        )

assert len(CHECKS) == 366
assert len(INTEGER_CHECKS) == 66

expected_checks = {
    (m, method, pattern)
    for m in MS
    for method in methods_for(m)
    for pattern in (
        "RANDOM", "ZERO", "NEGATIVE"
    )
}

assert Counter(
    (r["m"], r["method"], r["pattern"])
    for r in CHECKS
) == Counter(expected_checks)

print("Correctness records:", len(CHECKS))
print("INT32 audit records:", len(INTEGER_CHECKS))

print("Raw timing records:", len(RAW))
print("Measurement phases:", len(RAW) // BATCHES)
print("Timed full MLP calls:", len(RAW) * NODES)

print("PERSISTENT_RECORDS_PASS")


# ============================================================
# 14. Full MLP summaries and candidate dispatch
# ============================================================

groups = defaultdict(list)

for row in RAW:

    groups[
        row["m"],
        row["mode"],
        row["method"],
        row["round"],
    ].append(row["us"])

summary = []
dispatch = []

print("\n========== FINAL MLP RANKING ==========")

for mode in MODES:

    for m in MS:

        methods = methods_for(m)

        stats = {

            method: [

                median(groups[
                    m, mode, method, r
                ])

                for r in range(
                    1, ROUNDS + 1
                )
            ]

            for method in methods
        }

        medians = {
            method: median(values)
            for method, values in stats.items()
        }

        ordered = sorted(
            methods,
            key=medians.get,
        )

        baseline = (
            "A16_TRITON"
            if m == 1
            else "A8_TT"
        )

        print(
            f"\n{mode} M={m} "
            f"baseline={baseline}"
        )

        for method in ordered:

            ratios = [
                a / b

                for a, b in zip(
                    stats[baseline],
                    stats[method],
                )
            ]

            record = {
                "mode": mode,
                "m": m,
                "method": method,
                "median_us": medians[method],
                "phase_cv_percent": cv(
                    stats[method]
                ),
                "baseline": baseline,
                "paired_speedup": median(ratios),
                "wins": sum(v > 1 for v in ratios),
            }

            summary.append(record)

            print(
                f"{method:14s} "
                f"MLP={medians[method]:9.3f} us "
                f"CV={record['phase_cv_percent']:.3f}% "
                f"paired={record['paired_speedup']:.4f}x "
                f"wins={record['wins']}/4"
            )

        # Candidate selection is restricted to
        # quantized implementations.
        #
        # BF16 is retained as an external reference.

        quantized = [
            method for method in ordered
            if method != "BF16"
        ]

        best = quantized[0]
        second = quantized[1]

        best_a8 = min(
            A8_METHODS,
            key=medians.get,
        )

        ratios = [
            a / b
            for a, b in zip(
                stats[second],
                stats[best],
            )
        ]

        record = {
            "mode": mode,
            "m": m,
            "candidate": best,
            "candidate_us": medians[best],
            "second": second,
            "second_us": medians[second],
            "paired_vs_second": median(ratios),
            "wins_vs_second": sum(
                v > 1 for v in ratios
            ),
            "best_w8a8": best_a8,
            "w8a8_us": medians[best_a8],
            "bf16_us": medians["BF16"],
            "triton_w8a8_us": medians["A8_TT"],
        }

        dispatch.append(record)

        print(
            f"CANDIDATE {best} "
            f"vs {second}: "
            f"{median(ratios):.4f}x "
            f"wins={record['wins_vs_second']}/4"
        )

assert len(summary) == 244
assert len(dispatch) == 22

Path("hybrid_mlp_results.json").write_text(
    json.dumps({
        "summary": summary,
        "dispatch_candidates": dispatch,
        "correctness": CHECKS,
        "integer_checks": INTEGER_CHECKS,
        "raw_records": len(RAW),
        "timed_mlp_calls": len(RAW) * NODES,
    }, indent=2)
)

# Measured points only. No automatic interpolation.

Path("dispatch_candidates.json").write_text(
    json.dumps(dispatch, indent=2)
)

print("\n========== COMPACT DISPATCH TABLE ==========")

for mode in MODES:

    print(f"\n{mode}")

    print(
        "  M"
        "       BF16"
        "      A8_TT"
        "       BEST"
        "  CANDIDATE"
        "  WINS"
    )

    for r in dispatch:

        if r["mode"] != mode:
            continue

        print(
            f"{r['m']:3d} "
            f"{r['bf16_us']:10.3f} "
            f"{r['triton_w8a8_us']:10.3f} "
            f"{r['candidate_us']:10.3f} "
            f"{r['candidate']:14s} "
            f"{r['wins_vs_second']}/4"
        )


print("\n========== BF16 QUALITY COMPARISON ==========")

for method in (
    "A8_TT",
    "A8_SS",
    "A8_LL",
    "A16_TRITON",
    "A16_CUDA_ACT",
    "A16_V7",
):

    records = [

        r for r in CHECKS

        if r["method"] == method
        and r["pattern"] != "ZERO"
    ]

    errors = [
        r["bf16_rel_l2"]
        for r in records
    ]

    print(
        f"{method:14s} "
        f"median_L2={median(errors):.6f} "
        f"max_L2={max(errors):.6f}"
    )

print("KERNEL01_05_FINAL_WORKLOAD_PASS")

