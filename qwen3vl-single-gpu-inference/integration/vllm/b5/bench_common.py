
import os
import json
import time
import statistics
import itertools
import subprocess
from pathlib import Path

import torch

from backend_common import (
    quantize,
    load_weight,
    math_reference,
    compare,
)

from graph_common import run_backend


DEVICE = torch.device("cuda:0")

BACKENDS = (
    "TRITON",
    "CUDA_V3",
    "CUDA_V5",
)

SEED = 2026
WARMUP = 10
REPEATS = 100
CYCLES = 2

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

RAW = []
SUMMARY = []
GPU_STATES = []


# ============================================================
# 1. GPU telemetry
# ============================================================

def gpu_snapshot(label):

    fields = (
        "memory.used,"
        "utilization.gpu,"
        "temperature.gpu,"
        "power.draw,"
        "clocks.sm,"
        "clocks.mem"
    )

    try:

        result = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.environ["BENCH_GPU_UUID"],
                "--query-gpu=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()

        record = {
            "label": label,
            "fields": fields.split(","),
            "values": [
                x.strip()
                for x in result.split(",")
            ],
        }

        GPU_STATES.append(record)

        print(f"[GPU {label}] {result}")

    except Exception as e:

        print(
            f"[GPU telemetry unavailable] {e}"
        )


# ============================================================
# 2. Real model weights
# ============================================================

def load_projection(name):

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

        assert w.shape == (24576, 4096)

    elif name == "DOWN":

        w = load_weight(
            "down_proj"
        ).to(
            DEVICE,
            dtype=torch.bfloat16,
        )

        assert w.shape == (4096, 12288)

    else:
        raise ValueError(name)

    q, s = quantize(
        w.contiguous()
    )

    del w

    return q, s


# ============================================================
# 3. Benchmark one batch
# ============================================================

def measure(fn, start, stop, stream):

    # Warmup outside measured interval
    for _ in range(WARMUP):
        fn()

    stream.synchronize()

    start.record(stream)

    host_start = time.perf_counter_ns()

    for _ in range(REPEATS):
        fn()

    host_enqueue_end = time.perf_counter_ns()

    stop.record(stream)
    stop.synchronize()

    host_finish = time.perf_counter_ns()

    event_us = (
        start.elapsed_time(stop)
        * 1000.0
        / REPEATS
    )

    enqueue_us = (
        host_enqueue_end - host_start
    ) / 1000.0 / REPEATS

    wall_us = (
        host_finish - host_start
    ) / 1000.0 / REPEATS

    return {
        "event_us": event_us,
        "enqueue_us": enqueue_us,
        "wall_us": wall_us,
    }


# ============================================================
# 4. Unified benchmark
# ============================================================

@torch.no_grad()
def run_case(name):

    q, s = load_projection(name)

    n, k = q.shape

    x = torch.randn(
        (1, k),
        dtype=torch.bfloat16,
        device=DEVICE,
    ).contiguous()

    out = torch.empty(
        (n,),
        dtype=torch.bfloat16,
        device=DEVICE,
    )

    stream = torch.cuda.current_stream(DEVICE)

    print(
        f"\n===== {name}: "
        f"N={n} K={k} ====="
    )

    print(
        "Weight MiB:",
        q.numel() / 2**20,
    )

    # --------------------------------------------------------
    # A. Shared input correctness check
    # --------------------------------------------------------

    ref = math_reference(x, q, s)

    expected = {}

    for backend in BACKENDS:

        out.fill_(float("nan"))

        run_backend(
            backend,
            x, q, s, out,
        )

        stream.synchronize()

        metrics = compare(
            backend + " vs FP64",
            out,
            ref,
        )

        assert metrics["rel_l2"] <= 0.005

        expected[backend] = out.clone()

    del ref

    # --------------------------------------------------------
    # B. Bind identical tensors to all backends
    # --------------------------------------------------------

    functions = {
        backend: (
            lambda backend=backend:
                run_backend(
                    backend,
                    x, q, s, out,
                )
        )
        for backend in BACKENDS
    }

    # Warm all backends before recording benchmark.
    # This excludes first-use Triton compilation.
    for backend in BACKENDS:

        for _ in range(30):
            functions[backend]()

    stream.synchronize()

    start = torch.cuda.Event(
        enable_timing=True
    )

    stop = torch.cuda.Event(
        enable_timing=True
    )

    # Initialize reusable event objects before timing.
    start.record(stream)
    stop.record(stream)
    stop.synchronize()

    gpu_snapshot(name + "_BEFORE")

    # --------------------------------------------------------
    # C. Balanced execution order
    # --------------------------------------------------------

    orders = list(
        itertools.permutations(BACKENDS)
    )

    local = []

    round_id = 0

    for cycle in range(CYCLES):

        cycle_orders = (
            orders
            if cycle % 2 == 0
            else list(reversed(orders))
        )

        for order in cycle_orders:

            round_id += 1

            line = []

            for backend in order:

                result = measure(
                    functions[backend],
                    start,
                    stop,
                    stream,
                )

                record = {
                    "case": name,
                    "shape": [n, k],
                    "round": round_id,
                    "backend": backend,
                    **result,
                }

                local.append(record)
                RAW.append(record)

                line.append(
                    f"{backend}="
                    f"{result['event_us']:.3f}"
                )

            print(
                f"Round {round_id:02d}: "
                + " ".join(line)
                + " us"
            )

    gpu_snapshot(name + "_AFTER")

    # --------------------------------------------------------
    # D. Post-benchmark correctness
    # --------------------------------------------------------

    for backend in BACKENDS:

        out.fill_(float("nan"))

        functions[backend]()

        stream.synchronize()

        assert torch.equal(
            out,
            expected[backend],
        ), f"{backend}: output changed"

    print("Post-benchmark correctness: PASS")

    # --------------------------------------------------------
    # E. Statistics
    # --------------------------------------------------------

    useful_bytes = (
        n * k
        + 2 * k
        + 4 * n
        + 2 * n
    )

    case_summary = {}

    for backend in BACKENDS:

        rows = [
            r for r in local
            if r["backend"] == backend
        ]

        assert len(rows) == 12

        event = [
            r["event_us"]
            for r in rows
        ]

        enqueue = [
            r["enqueue_us"]
            for r in rows
        ]

        wall = [
            r["wall_us"]
            for r in rows
        ]

        med = statistics.median(event)

        result = {
            "case": name,
            "shape": [n, k],
            "backend": backend,
            "samples": len(rows),
            "event_median_us": med,
            "event_min_us": min(event),
            "event_max_us": max(event),
            "event_cv_percent": (
                statistics.pstdev(event)
                / statistics.mean(event)
                * 100
            ),
            "enqueue_median_us":
                statistics.median(enqueue),
            "wall_median_us":
                statistics.median(wall),
            "effective_bw_gbs":
                useful_bytes / (med * 1000),
        }

        case_summary[backend] = result
        SUMMARY.append(result)

    baseline = case_summary[
        "TRITON"
    ]["event_median_us"]

    print("\n========== CASE SUMMARY ==========")

    for backend in BACKENDS:

        r = case_summary[backend]

        speedup = (
            baseline
            / r["event_median_us"]
        )

        r["speedup_vs_triton"] = speedup

        print(
            f"{backend:8s} "
            f"event={r['event_median_us']:.3f} us "
            f"enqueue={r['enqueue_median_us']:.3f} us "
            f"wall={r['wall_median_us']:.3f} us "
            f"BW={r['effective_bw_gbs']:.3f} GB/s "
            f"CV={r['event_cv_percent']:.3f}% "
            f"speedup={speedup:.4f}x"
        )

        print(
            f"         "
            f"min={r['event_min_us']:.3f} us "
            f"max={r['event_max_us']:.3f} us"
        )

    winner = min(
        BACKENDS,
        key=lambda b:
            case_summary[b]["event_median_us"],
    )

    print("Observed fastest backend:", winner)

    stream.synchronize()


# ============================================================
# Main
# ============================================================
