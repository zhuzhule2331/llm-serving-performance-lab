
from pathlib import Path

import torch
import triton

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


# ============================================================
# Explicit GPU layouts
# ============================================================

CONFIGS = {
    "G_TRITON": {
        "br": 4,
        "bk": 1024,
        "warps": 4,
        "layout": gl.BlockedLayout(
            [1, 16],
            [1, 32],
            [2, 2],
            [1, 0],
        ),
    },

    "G_W2R1": {
        "br": 2,
        "bk": 512,
        "warps": 2,
        "layout": gl.BlockedLayout(
            [1, 16],
            [1, 32],
            [2, 1],
            [1, 0],
        ),
    },

    "G_W2R2": {
        "br": 1,
        "bk": 1024,
        "warps": 2,
        "layout": gl.BlockedLayout(
            [1, 16],
            [1, 32],
            [1, 2],
            [1, 0],
        ),
    },

    "G_W4R4": {
        "br": 1,
        "bk": 2048,
        "warps": 4,
        "layout": gl.BlockedLayout(
            [1, 16],
            [1, 32],
            [1, 4],
            [1, 0],
        ),
    },
}


# ============================================================
# W8A16 GEMV using explicit BlockedLayout
# ============================================================

CONFIGS = {
    name: CONFIGS[name]
    for name in ("G_W2R2", "G_W4R4")
}

CONFIGS["G_W4R4_RT"] = dict(
    CONFIGS["G_W4R4"]
)


@gluon.jit
def w8_gluon(
    X,
    WQ,
    S,
    Y,
    N: gl.constexpr,
    K: gl.constexpr,
    BR: gl.constexpr,
    BK: gl.constexpr,
    LAYOUT: gl.constexpr,
):

    pid = gl.program_id(0)

    rows = (
        pid * BR
        + gl.arange(
            0, BR,
            layout=gl.SliceLayout(
                1, LAYOUT
            ),
        )
    )

    kk = gl.arange(
        0, BK,
        layout=gl.SliceLayout(
            0, LAYOUT
        ),
    )

    partial = gl.zeros(
        (BR, BK),
        gl.float32,
        layout=LAYOUT,
    )

    for step in range(
        (K + BK - 1) // BK
    ):

        k = step * BK + kk

        weight = gl.load(
            WQ
            + rows[:, None] * K
            + k[None, :],

            mask=(
                (rows[:, None] < N)
                &
                (k[None, :] < K)
            ),

            other=0,
        ).to(gl.float32)

        activation = gl.load(
            X + k,
            mask=k < K,
            other=0,
        ).to(gl.float32)

        partial += (
            weight
            * activation[None, :]
        )

    value = gl.sum(
        partial,
        axis=1,
    )

    scale = gl.load(
        S + rows,
        mask=rows < N,
        other=0,
    )

    result = (
        value * scale
    ).to(gl.bfloat16)

    gl.store(
        Y + rows,
        result,
        mask=rows < N,
    )


@gluon.jit(do_not_specialize=["STEPS"])
def w8_gluon_runtime(
    X,
    WQ,
    S,
    Y,
    STEPS,
    N: gl.constexpr,
    K: gl.constexpr,
    BR: gl.constexpr,
    BK: gl.constexpr,
    LAYOUT: gl.constexpr,
):

    pid = gl.program_id(0)

    rows = (
        pid * BR
        + gl.arange(
            0, BR,
            layout=gl.SliceLayout(
                1, LAYOUT
            ),
        )
    )

    kk = gl.arange(
        0, BK,
        layout=gl.SliceLayout(
            0, LAYOUT
        ),
    )

    partial = gl.zeros(
        (BR, BK),
        gl.float32,
        layout=LAYOUT,
    )

    for step in range(STEPS):

        k = step * BK + kk

        weight = gl.load(
            WQ
            + rows[:, None] * K
            + k[None, :],

            mask=(
                (rows[:, None] < N)
                &
                (k[None, :] < K)
            ),

            other=0,
        ).to(gl.float32)

        activation = gl.load(
            X + k,
            mask=k < K,
            other=0,
        ).to(gl.float32)

        partial += (
            weight
            * activation[None, :]
        )

    value = gl.sum(
        partial,
        axis=1,
    )

    scale = gl.load(
        S + rows,
        mask=rows < N,
        other=0,
    )

    result = (
        value * scale
    ).to(gl.bfloat16)

    gl.store(
        Y + rows,
        result,
        mask=rows < N,
    )



# ============================================================
# Python launcher
# ============================================================

def run_gluon(name, x, q, s, out):

    cfg = CONFIGS[name]

    n, k = q.shape

    assert x.shape == (1, k)
    assert s.shape == (n,)
    assert out.shape == (n,)

    assert x.dtype == torch.bfloat16
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    assert out.dtype == torch.bfloat16

    assert all(
        t.is_cuda and t.is_contiguous()
        and t.device == x.device
        for t in (x, q, s, out)
    )

    grid = (
        triton.cdiv(n, cfg["br"]),
    )

    if name == "G_W4R4_RT":

        steps = (k + cfg["bk"] - 1) // cfg["bk"]

        assert steps > 0

        return w8_gluon_runtime[grid](
            x, q, s, out,
            steps,
            n, k,
            cfg["br"],
            cfg["bk"],
            cfg["layout"],
            num_warps=cfg["warps"],
        )

    return w8_gluon[grid](
        x, q, s, out,
        n, k,
        cfg["br"],
        cfg["bk"],
        cfg["layout"],
        num_warps=cfg["warps"],
    )


# ============================================================
# Save compiler artifacts for real model shapes
# ============================================================

def dump_compiler_artifacts(
    name, n, k, compiled
):

    root = Path(
        "compiler_artifacts"
    ) / f"{name}_N{n}_K{k}"

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for key in (
        "ttir",
        "ttgir",
        "llir",
        "ptx",
        "cubin",
    ):

        if key not in compiled.asm:
            continue

        value = compiled.asm[key]

        path = root / f"kernel.{key}"

        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            path.write_text(str(value))

    metadata = {
        "name": name,
        "shape": [n, k],
        "n_regs": getattr(
            compiled, "n_regs", None
        ),
        "n_spills": getattr(
            compiled, "n_spills", None
        ),
        "shared": getattr(
            compiled.metadata,
            "shared",
            None,
        ),
        "num_warps": getattr(
            compiled.metadata,
            "num_warps",
            None,
        ),
    }

    import json

    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("COMPILER:", metadata)



# ============================================================
# Preserve the validated Gluon backends
# ============================================================

_original_run_gluon = run_gluon

CONFIGS = {
    name: CONFIGS[name]
    for name in ("G_W2R2", "G_W4R4_RT")
}


# ============================================================
# Load and reduction layouts
# ============================================================

LC_LOAD = gl.BlockedLayout(
    [1, 16],
    [1, 32],
    [4, 1],
    [1, 0],
)

LC_TARGETS = {
    "G_LC_DIRECT": LC_LOAD,

    "G_LC_WARP": gl.BlockedLayout(
        [1, 4],
        [1, 32],
        [4, 1],
        [1, 0],
    ),

    "G_LC_CROSS": gl.BlockedLayout(
        [1, 4],
        [1, 32],
        [1, 4],
        [1, 0],
    ),
}

for _name, _layout in LC_TARGETS.items():

    CONFIGS[_name] = {
        "br": 4,
        "bk": 512,
        "warps": 4,
        "layout": LC_LOAD,
        "reduce_layout": _layout,
    }


# ============================================================
# Same load layout and runtime loop.
# Convert layout once, immediately before reduction.
# ============================================================

@gluon.jit(do_not_specialize=["STEPS"])
def w8_gluon_lc(
    X,
    WQ,
    S,
    Y,
    STEPS,
    N: gl.constexpr,
    K: gl.constexpr,
    BR: gl.constexpr,
    BK: gl.constexpr,
    LOAD: gl.constexpr,
    REDUCE: gl.constexpr,
    CONVERT: gl.constexpr,
):

    pid = gl.program_id(0)

    rows = pid * BR + gl.arange(
        0, BR,
        layout=gl.SliceLayout(1, LOAD),
    )

    kk = gl.arange(
        0, BK,
        layout=gl.SliceLayout(0, LOAD),
    )

    partial = gl.zeros(
        (BR, BK),
        gl.float32,
        layout=LOAD,
    )

    for step in range(STEPS):

        k = step * BK + kk

        w = gl.load(
            WQ
            + rows[:, None] * K
            + k[None, :],

            mask=(
                (rows[:, None] < N)
                &
                (k[None, :] < K)
            ),

            other=0,
        ).to(gl.float32)

        x = gl.load(
            X + k,
            mask=k < K,
            other=0,
        ).to(gl.float32)

        partial += w * x[None, :]

    # Only the epilogue layout is changed.
    if CONVERT:

        partial = gl.convert_layout(
            partial, REDUCE
        )

    value = gl.sum(
        partial,
        axis=1,
    )

    # Reconstruct the output row indices using
    # the slice of the reduction layout.
    out_rows = pid * BR + gl.arange(
        0, BR,
        layout=gl.SliceLayout(1, REDUCE),
    )

    scales = gl.load(
        S + out_rows,
        mask=out_rows < N,
        other=0,
    )

    result = (
        value * scales
    ).to(gl.bfloat16)

    gl.store(
        Y + out_rows,
        result,
        mask=out_rows < N,
    )


# ============================================================
# Unified backend dispatcher
# ============================================================

def run_gluon(name, x, q, s, out):

    if name not in LC_TARGETS:

        return _original_run_gluon(
            name, x, q, s, out
        )

    n, k = q.shape

    assert x.shape == (1, k)
    assert s.shape == (n,)
    assert out.shape == (n,)

    assert x.dtype == torch.bfloat16
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    assert out.dtype == torch.bfloat16

    assert all(
        t.is_cuda
        and t.is_contiguous()
        and t.device == x.device
        for t in (x, q, s, out)
    )

    cfg = CONFIGS[name]

    br = cfg["br"]
    bk = cfg["bk"]

    steps = triton.cdiv(k, bk)

    return w8_gluon_lc[
        (triton.cdiv(n, br),)
    ](
        x, q, s, out,
        steps,
        n, k,
        br, bk,
        cfg["layout"],
        cfg["reduce_layout"],
        name != "G_LC_DIRECT",
        num_warps=4,
    )

