
import csv
import ctypes as C
import gc
import json
import math
import os
import statistics as st
import time

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from triton.language.extra import libdevice
from safetensors import safe_open

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

DEVICE = torch.device("cuda:0")
MODEL_ROOT = Path(os.environ["MODEL_ROOT"])

MS = (1, 8, 32, 64, 128, 256)

ROUNDS = 4
BATCHES = 20
NODES = 5

FULL_METHODS = (
    "TRITON_SPLIT",
    "TRITON_FUSED",
    "CUTLASS_SMALL",
    "CUTLASS_LARGE",
)

CORE_METHODS = (
    "TRITON_SPLIT",
    "CUTLASS_SMALL",
    "CUTLASS_LARGE",
)

MODES = ("DENSE", "PACED")

VALIDATIONS = []
COMPILER = []
RAW = []

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("Triton:", triton.__version__)
print("MODEL_ROOT:", MODEL_ROOT)


# ============================================================
# 1. Load real Qwen3-VL layer-0 weights
# ============================================================

def load_weight(projection):

    suffix = (
        f".layers.0.mlp."
        f"{projection}.weight"
    )

    index_path = (
        MODEL_ROOT / "model.safetensors.index.json"
    )

    matches = []

    if index_path.is_file():

        index = json.loads(index_path.read_text())

        for key, shard in index["weight_map"].items():

            if key.endswith(suffix):

                matches.append(
                    (key, MODEL_ROOT / shard)
                )

    else:

        for shard in sorted(
            MODEL_ROOT.glob("*.safetensors")
        ):

            with safe_open(
                str(shard),
                framework="pt",
                device="cpu",
            ) as f:

                for key in f.keys():

                    if key.endswith(suffix):

                        matches.append((key, shard))

    assert len(matches) == 1, (
        projection, matches
    )

    key, shard = matches[0]

    print(
        "WEIGHT:",
        projection,
        key,
        shard.name,
        flush=True,
    )

    with safe_open(
        str(shard),
        framework="pt",
        device="cpu",
    ) as f:

        weight = f.get_tensor(key)

    assert weight.dtype == torch.bfloat16
    assert weight.ndim == 2

    return weight


def quantize_weight(w):

    n, k = w.shape

    q = torch.empty(
        (n, k),
        dtype=torch.int8,
        device=DEVICE,
    )

    s = torch.empty(
        n,
        dtype=torch.float32,
        device=DEVICE,
    )

    for start in range(0, n, 128):

        end = min(start + 128, n)

        part = w[start:end].to(
            device=DEVICE,
            dtype=torch.float32,
        )

        scale = (
            part.abs()
            .amax(dim=1)
            .clamp_min(1e-8)
            / 127.0
        )

        q[start:end].copy_(
            torch.round(
                part / scale[:, None]
            ).clamp(-127, 127).to(torch.int8)
        )

        s[start:end].copy_(scale)

    torch.cuda.synchronize()

    assert torch.isfinite(s).all().item()
    assert (s > 0).all().item()

    return q, s


def load_projection(case):

    if case == "GATE_UP":

        gate = load_weight("gate_proj")
        up = load_weight("up_proj")

        assert gate.shape == (12288, 4096)
        assert up.shape == (12288, 4096)

        w = torch.cat(
            [gate, up], dim=0
        ).contiguous()

        del gate, up

    elif case == "DOWN":

        w = load_weight("down_proj").contiguous()

        assert w.shape == (4096, 12288)

    else:

        raise ValueError(case)

    q, s = quantize_weight(w)

    print(
        "PROJECTION:",
        case,
        "shape=", tuple(w.shape),
        "quantized MiB=",
        q.numel() / 2**20,
        flush=True,
    )

    return w, q, s


# ============================================================
# 2. Per-token INT8 activation quantization
# ============================================================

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


# ============================================================
# 3. Triton INT8 GEMM
#
# Same logical configuration family as our previous
# W8A8 path: BM64 / BN128 / BK128 / GROUP_M4.
#
# FUSED=False: INT32 output.
# FUSED=True:  apply both scales and write BF16.
# ============================================================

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


# ============================================================
# 4. Shared dequantization epilogue
# ============================================================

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


# ============================================================
# 5. CUTLASS ctypes bridge
# ============================================================

lib = C.CDLL(
    str(Path("libcutlass_int8.so").resolve())
)

lib.gemm_create.argtypes = [
    C.c_int,
    C.c_int,
    C.c_int,
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.c_void_p,
    C.POINTER(C.c_int),
]

lib.gemm_create.restype = C.c_void_p

lib.gemm_run.argtypes = [
    C.c_void_p,
    C.c_void_p,
]

lib.gemm_run.restype = C.c_int

lib.gemm_destroy.argtypes = [
    C.c_void_p,
]

lib.gemm_destroy.restype = None


def current_stream():

    return torch.cuda.current_stream().cuda_stream


class CutlassRunner:

    def __init__(self, method, aq, wq, out):

        m, k = aq.shape
        n = wq.shape[0]

        assert aq.dtype == torch.int8
        assert wq.dtype == torch.int8
        assert out.dtype == torch.int32

        assert out.shape == (m, n)

        assert all(
            t.is_cuda
            and t.is_contiguous()
            and t.device == DEVICE
            and t.data_ptr() % 16 == 0

            for t in (aq, wq, out)
        )

        kind = (
            0 if method == "CUTLASS_LARGE"
            else 1
        )

        error = C.c_int(-999)

        self.handle = lib.gemm_create(
            kind,
            m, n, k,
            aq.data_ptr(),
            wq.data_ptr(),
            out.data_ptr(),
            current_stream(),
            C.byref(error),
        )

        assert self.handle and error.value == 0, (
            method,
            m, n, k,
            error.value,
        )

        # Keep captured tensor addresses alive.

        self.refs = (aq, wq, out)

    def run(self):

        status = lib.gemm_run(
            self.handle,
            current_stream(),
        )

        assert status == 0, status

    def close(self):

        if self.handle:

            lib.gemm_destroy(self.handle)

            self.handle = None


# ============================================================
# 6. Compiler artifact preservation
# ============================================================

def dump_compiler(name, compiled):

    path = Path("compiler_artifacts") / name

    if path.exists():
        return

    path.mkdir(parents=True)

    record = {
        "name": name,
        "n_regs": getattr(
            compiled, "n_regs", None
        ),
        "n_spills": getattr(
            compiled, "n_spills", None
        ),
        "shared": getattr(
            compiled.metadata, "shared", None
        ),
    }

    for key, value in compiled.asm.items():

        file = path / f"kernel.{key}"

        if isinstance(value, str):
            file.write_text(value)

        elif isinstance(
            value, (bytes, bytearray)
        ):
            file.write_bytes(value)

    COMPILER.append(record)

    (path / "metadata.json").write_text(
        json.dumps(record, indent=2)
    )

    print("COMPILER:", record)


# ============================================================
# 7. Exact integer reference checks
#
# Independent CPU INT64 dot products.
# All three split backends are also compared
# across every output element.
# ============================================================

def sample_coordinates(m, n):

    rng = np.random.default_rng(
        20261125 + m + n
    )

    coords = {
        (r, c)

        for r in (
            0, 1, 7, 31, 63, 64,
            127, 128, m - 1,
        )

        for c in (
            0, 1, 7, 63, 127, 128,
            255, n - 1,
        )

        if r < m and c < n
    }

    target = min(
        m * n,
        len(coords) + 257,
    )

    while len(coords) < target:

        coords.add((
            int(rng.integers(m)),
            int(rng.integers(n)),
        ))

    coords = sorted(coords)

    return (
        torch.tensor(
            [r for r, _ in coords],
            device=DEVICE,
            dtype=torch.long,
        ),

        torch.tensor(
            [c for _, c in coords],
            device=DEVICE,
            dtype=torch.long,
        ),
    )


def integer_reference(aq, wq, rows, cols):

    a = (
        aq.index_select(0, rows)
        .cpu()
        .numpy()
        .astype(np.int64)
    )

    w = (
        wq.index_select(0, cols)
        .cpu()
        .numpy()
        .astype(np.int64)
    )

    ref = (
        a * w
    ).sum(axis=1, dtype=np.int64)

    assert (
        ref >= np.iinfo(np.int32).min
    ).all()

    assert (
        ref <= np.iinfo(np.int32).max
    ).all()

    return torch.from_numpy(
        ref.astype(np.int32)
    ).to(DEVICE)


def relative_l2(actual, ref):

    a = actual.float()
    b = ref.float()

    return (
        torch.linalg.vector_norm(a - b)
        / torch.linalg.vector_norm(b).clamp_min(
            1e-12
        )
    ).item()


def capture(fn, stream):

    # Compile and warm up outside graph capture.

    for _ in range(3):
        fn()

    stream.synchronize()

    g = torch.cuda.CUDAGraph()

    with torch.cuda.graph(g, stream=stream):

        for _ in range(NODES):
            fn()

    g.replay()

    stream.synchronize()

    return g


# ============================================================
# 8. Shape-specific benchmark
# ============================================================

def run_case(case, wbf, wq, sw, m, raw_writer, raw_file):

    n, k = wq.shape

    print(
        f"\n===== {case} M={m} N={n} K={k} =====",
        flush=True,
    )

    stream = torch.cuda.Stream()

    stream.wait_stream(
        torch.cuda.current_stream()
    )

    with torch.cuda.stream(stream):

        x = torch.empty(
            (m, k),
            dtype=torch.bfloat16,
            device=DEVICE,
        )

        aq = torch.empty_like(
            x, dtype=torch.int8
        )

        sx = torch.empty(
            m,
            dtype=torch.float32,
            device=DEVICE,
        )

        ds = {

            name: torch.empty(
                (m, n),
                dtype=torch.int32,
                device=DEVICE,
            )

            for name in CORE_METHODS
        }

        ys = {

            name: torch.empty(
                (m, n),
                dtype=torch.bfloat16,
                device=DEVICE,
            )

            for name in FULL_METHODS
        }

        runners = {

            method: CutlassRunner(
                method,
                aq,
                wq,
                ds[method],
            )

            for method in (
                "CUTLASS_SMALL",
                "CUTLASS_LARGE",
            )
        }

        def fill_input(seed, mode):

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

            if mode == "ZERO":
                x.zero_()

            elif mode == "NEGATIVE":
                x.abs_().neg_()

            elif mode == "RANDOM":
                pass

            else:
                raise ValueError(mode)

        def quant():

            return quantize_x(x, aq, sx)

        def core(method):

            if method == "TRITON_SPLIT":

                return run_triton(
                    aq, wq, sx, sw,
                    ds[method],
                    False,
                )

            runners[method].run()

        def full(method):

            quant()

            if method == "TRITON_FUSED":

                return run_triton(
                    aq, wq, sx, sw,
                    ys[method],
                    True,
                )

            core(method)

            return epilogue(
                ds[method],
                sx,
                sw,
                ys[method],
            )

        fill_input(
            20261125 + m,
            "RANDOM",
        )

        compiled_q = quant()

        dump_compiler(
            f"{case}_QUANT_M{m}",
            compiled_q,
        )

        compiled_t = core("TRITON_SPLIT")

        dump_compiler(
            f"{case}_TRITON_CORE_M{m}",
            compiled_t,
        )

        compiled_f = full("TRITON_FUSED")

        dump_compiler(
            f"{case}_TRITON_FUSED_M{m}",
            compiled_f,
        )

        graphs = {}

        for method in CORE_METHODS:

            graphs["CORE", method] = capture(
                lambda method=method: core(method),
                stream,
            )

        for method in FULL_METHODS:

            graphs["FULL", method] = capture(
                lambda method=method: full(method),
                stream,
            )

        print(
            "Graph captures:",
            len(graphs),
            "PASS",
        )

        rows, cols = sample_coordinates(m, n)


        # ====================================================
        # Validate quantization and all backend outputs.
        # ====================================================

        def validate(pattern, seed):

            fill_input(seed, pattern)

            quant()

            xf = x.float()

            sx_ref = (
                xf.abs()
                .amax(dim=1)
                .clamp_min(1e-8)
                / 127.0
            )

            torch.testing.assert_close(
                sx,
                sx_ref,
                atol=1e-12,
                rtol=1e-6,
            )

            # Reference uses actual scale values.
            # This isolates rounding correctness.

            q_ref = torch.round(
                xf / sx[:, None]
            ).clamp(-127, 127).to(torch.int8)

            assert torch.equal(aq, q_ref), (
                case,
                m,
                pattern,
                "activation quantization mismatch",
            )

            ref_i32 = integer_reference(
                aq, wq, rows, cols
            )

            # Test pure GEMM graph replay.

            for method in CORE_METHODS:

                ds[method].fill_(0x5a5a5a5a)

                graphs["CORE", method].replay()

                stream.synchronize()

                assert torch.equal(
                    ds[method][rows, cols],
                    ref_i32,
                ), (case, m, pattern, method)

            baseline = ds["TRITON_SPLIT"]

            for method in CORE_METHODS:

                assert torch.equal(
                    ds[method],
                    baseline,
                ), (
                    case, m, pattern,
                    method,
                    "INT32 full comparison",
                )

            ref_y = (
                baseline.float()
                * sx[:, None]
                * sw[None, :]
            ).to(torch.bfloat16)

            # Check full eager and graph separately.

            for method in FULL_METHODS:

                ys[method].fill_(float("nan"))

                full(method)

                eager = ys[method].clone()

                ys[method].fill_(float("nan"))

                graphs["FULL", method].replay()

                stream.synchronize()

                assert torch.equal(
                    ys[method], eager
                ), (
                    case, m, pattern,
                    method, "graph mismatch",
                )

                assert torch.isfinite(
                    ys[method]
                ).all().item()

                if method in CORE_METHODS:

                    assert torch.equal(
                        ds[method],
                        baseline,
                    )

                rel = relative_l2(
                    ys[method],
                    ref_y,
                )

                exact = int(
                    (ys[method] == ref_y)
                    .sum()
                    .item()
                )

                assert rel <= 0.005, (
                    case, m,
                    pattern, method, rel,
                )

                record = {
                    "case": case,
                    "m": m,
                    "n": n,
                    "k": k,
                    "pattern": pattern,
                    "method": method,
                    "cpu_i32_samples": (
                        len(rows)
                        if method in CORE_METHODS
                        else None
                    ),
                    "rel_l2": rel,
                    "exact": exact,
                    "total": m * n,
                }

                VALIDATIONS.append(record)

                print(
                    f"{pattern} {method:15s} "
                    f"rel_L2={rel:.9f} "
                    f"exact={exact}/{m*n} "
                    "PASS",
                    flush=True,
                )

            print(
                f"INT32 full compare: "
                f"{case} M={m} "
                f"{pattern} PASS"
            )

        validate("RANDOM", 100 + m)
        validate("ZERO", 200 + m)

        fill_input(300 + m, "RANDOM")

        quant()

        stream.synchronize()


        # ====================================================
        # 9. Paired Dense / Paced benchmark
        #
        # CORE and FULL are measured independently.
        # Every sample is a 5-node graph replay.
        # ====================================================

        start = torch.cuda.Event(
            enable_timing=True
        )

        stop = torch.cuda.Event(
            enable_timing=True
        )

        for scope, methods in (
            ("CORE", CORE_METHODS),
            ("FULL", FULL_METHODS),
        ):

            for r in range(1, ROUNDS + 1):

                order = list(methods)

                shift = (r - 1) % len(order)

                order = (
                    order[shift:]
                    + order[:shift]
                )

                modes = (
                    MODES
                    if r % 2
                    else MODES[::-1]
                )

                for method in order:

                    graph = graphs[scope, method]

                    for mode in modes:

                        stream.synchronize()

                        time.sleep(0.2)

                        times = []

                        for b in range(
                            1, BATCHES + 1
                        ):

                            start.record(stream)

                            graph.replay()

                            stop.record(stream)

                            stop.synchronize()

                            us = (
                                start.elapsed_time(stop)
                                * 1000
                                / NODES
                            )

                            assert (
                                math.isfinite(us)
                                and us > 0
                            )

                            times.append(us)

                            row = {
                                "case": case,
                                "m": m,
                                "n": n,
                                "k": k,
                                "scope": scope,
                                "mode": mode,
                                "method": method,
                                "round": r,
                                "batch": b,
                                "us": us,
                            }

                            raw_writer.writerow(row)

                            RAW.append(row)

                            if mode == "PACED":

                                time.sleep(0.01)

                        raw_file.flush()

                        med = st.median(times)

                        tops = (
                            2 * m * n * k
                            / med / 1e6
                        )

                        print(
                            f"{case} M={m:3d} "
                            f"{scope:4s} R{r} "
                            f"{mode:5s} "
                            f"{method:15s} "
                            f"time={med:9.3f} us "
                            f"TOPS={tops:8.3f}",
                            flush=True,
                        )

        validate("NEGATIVE", 400 + m)

        stream.synchronize()

        graphs.clear()

        gc.collect()

        for runner in runners.values():
            runner.close()

    torch.cuda.current_stream().wait_stream(
        stream
    )

    torch.cuda.synchronize()

    print(
        f"CASE_PASS {case} M={m}",
        flush=True,
    )


# ============================================================
# 10. Main experiment
# ============================================================

fields = [
    "case", "m", "n", "k",
    "scope", "mode", "method",
    "round", "batch", "us",
]

with open(
    "w8a8_raw.csv",
    "w",
    newline="",
) as raw_file:

    writer = csv.DictWriter(
        raw_file,
        fieldnames=fields,
    )

    writer.writeheader()

    for case in ("GATE_UP", "DOWN"):

        wbf, wq, sw = load_projection(case)

        for m in MS:

            run_case(
                case,
                wbf,
                wq,
                sw,
                m,
                writer,
                raw_file,
            )

        del wbf, wq, sw

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.synchronize()


# ============================================================
# 11. Verify complete experiment records
# ============================================================

expected = {

    (
        case, m, scope,
        mode, method, r, b
    )

    for case in ("GATE_UP", "DOWN")

    for m in MS

    for scope, methods in (
        ("CORE", CORE_METHODS),
        ("FULL", FULL_METHODS),
    )

    for mode in MODES

    for method in methods

    for r in range(1, ROUNDS + 1)

    for b in range(1, BATCHES + 1)
}

actual = Counter(

    (
        row["case"],
        row["m"],
        row["scope"],
        row["mode"],
        row["method"],
        row["round"],
        row["batch"],
    )

    for row in RAW
)

assert set(actual) == expected

assert all(
    v == 1 for v in actual.values()
)

assert len(RAW) == 13440
assert len(VALIDATIONS) == 144

with open("w8a8_raw.csv") as f:

    persisted = list(csv.DictReader(f))

assert len(persisted) == len(RAW)

for saved, original in zip(persisted, RAW):

    for key in fields:

        assert saved[key] == str(
            original[key]
        )

print("Raw CSV cross-check: PASS")
print("Correctness records:", len(VALIDATIONS))
print("Raw measurements:", len(RAW))
print("Measurement phases:", len(RAW) // BATCHES)
print("Timed graph workloads:", len(RAW) * NODES)


# ============================================================
# 12. Final shape-specific summaries
# ============================================================

groups = defaultdict(list)

for row in RAW:

    groups[
        row["case"],
        row["m"],
        row["scope"],
        row["mode"],
        row["method"],
        row["round"],
    ].append(row["us"])

summary = []

print("\n========== REAL W8A8 SUMMARY ==========")

for case in ("GATE_UP", "DOWN"):

    for scope, methods in (
        ("CORE", CORE_METHODS),
        ("FULL", FULL_METHODS),
    ):

        for mode in MODES:

            print(f"\n{case} {scope} {mode}")

            baseline = (
                "TRITON_FUSED"
                if scope == "FULL"
                else "TRITON_SPLIT"
            )

            for m in MS:

                stats = {}

                for method in methods:

                    phase = [

                        st.median(
                            groups[
                                case, m, scope,
                                mode, method, r
                            ]
                        )

                        for r in range(
                            1, ROUNDS + 1
                        )
                    ]

                    stats[method] = phase

                for method in methods:

                    values = stats[method]

                    med = st.median(values)

                    ratios = [

                        a / b

                        for a, b in zip(
                            stats[baseline],
                            values,
                        )
                    ]

                    record = {
                        "case": case,
                        "m": m,
                        "scope": scope,
                        "mode": mode,
                        "method": method,
                        "median_us": med,
                        "phase_cv_percent":
                            100 * st.pstdev(values)
                            / st.mean(values),
                        "paired_speedup":
                            st.median(ratios),
                        "wins":
                            sum(v > 1 for v in ratios),
                    }

                    summary.append(record)

                    print(
                        f"M={m:3d} "
                        f"{method:15s} "
                        f"time={med:9.3f} us "
                        f"CV={record['phase_cv_percent']:.3f}% "
                        f"paired={record['paired_speedup']:.4f}x "
                        f"wins={record['wins']}/4"
                    )

                winner = min(
                    methods,
                    key=lambda v:
                        st.median(stats[v]),
                )

                print(
                    f"  WINNER M={m}: {winner}"
                )

assert len(summary) == 168

Path("w8a8_real_results.json").write_text(
    json.dumps({
        "summary": summary,
        "correctness": VALIDATIONS,
        "compiler": COMPILER,
        "raw_records": len(RAW),
        "timed_workloads": len(RAW) * NODES,
        "rounds": ROUNDS,
        "nodes": NODES,
        "batches": BATCHES,
    }, indent=2)
)

print("\nKERNEL01_05F_WORKLOAD_PASS")

