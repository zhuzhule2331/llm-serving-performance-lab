
import gc
import json
import math

from pathlib import Path

import torch
import torch.nn.functional as F

import torch._dynamo
import torch._inductor.config

import w8a8_common as a8

from hybrid_ops import (
    hybrid_mlp,
    linear,
    H, I, G, DEVICE,
)

from strict_activation import strict_swiglu

torch.set_grad_enabled(False)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)

torch._dynamo.config.suppress_errors = False
torch._inductor.config.triton.cudagraphs = False

records = []

print("Torch:", torch.__version__)

print(
    "emulate_precision_casts:",
    getattr(
        torch._inductor.config,
        "emulate_precision_casts",
        "UNAVAILABLE",
    )
)

# Exact same real model weights.

wbf, wg, sg = a8.load_projection(
    "GATE_UP"
)
del wbf

wbf, wd, sd = a8.load_projection(
    "DOWN"
)
del wbf

for tensor in (wg, sg, wd, sd):

    torch._dynamo.mark_static(tensor)

# Same input seed as the original failure.
m = 2

gen = torch.Generator(
    device=DEVICE
).manual_seed(102)

x = torch.randn(
    (m, H),
    generator=gen,
    dtype=torch.bfloat16,
    device=DEVICE,
)

torch._dynamo.mark_static(x, 1)

torch.cuda.synchronize()


def report(label, actual, reference):

    assert actual.shape == reference.shape
    assert actual.dtype == reference.dtype

    assert torch.isfinite(
        actual
    ).all().item()

    exact = int(
        (actual == reference).sum().item()
    )

    a = actual.float()
    b = reference.float()

    diff = a - b

    rel_l2 = (
        torch.linalg.vector_norm(diff)
        / torch.linalg.vector_norm(b)
          .clamp_min(1e-12)
    ).item()

    max_abs = diff.abs().max().item()

    record = {
        "label": label,
        "dtype": str(actual.dtype),
        "shape": list(actual.shape),
        "exact": exact,
        "total": actual.numel(),
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "passed": exact == actual.numel(),
    }

    assert math.isfinite(rel_l2)

    records.append(record)

    print(
        f"{label:30s} "
        f"exact={exact}/{actual.numel()} "
        f"rel_L2={rel_l2:.9f} "
        f"max_abs={max_abs:.9f} "
        f"{'PASS' if record['passed'] else 'DIFF'}",
        flush=True,
    )

    return record["passed"]


def compile_run(fn, value):

    torch.cuda.synchronize()

    torch._dynamo.reset()

    torch._dynamo.mark_static(value, 1)

    compiled = torch.compile(
        fn,
        backend="inductor",
        fullgraph=True,
        dynamic=True,
    )

    result = compiled(value)

    torch.cuda.synchronize()

    del compiled

    return result


# ============================================================
# Reference stages
# ============================================================

def gate_forward(x):

    return linear(
        x, wg, sg, "S"
    )


def activation(gu):

    return (
        F.silu(gu[:, :I])
        * gu[:, I:]
    )


def down_forward(mid):

    return linear(
        mid, wd, sd, "S"
    )


def quant_mid(mid):

    q = torch.empty_like(
        mid, dtype=torch.int8
    )

    scale = torch.empty(
        mid.shape[0],
        dtype=torch.float32,
        device=mid.device,
    )

    a8.quantize_x(
        mid, q, scale
    )

    return q, scale


def original_full(x):

    return hybrid_mlp(
        x, wg, sg, wd, sd,
        "A8_SS",
    )


def strict_full(x):

    gu = gate_forward(x)

    mid = strict_swiglu(gu)

    return down_forward(mid)


gu_ref = gate_forward(x)

mid_ref = activation(gu_ref)

q_ref, s_ref = quant_mid(mid_ref)

y_ref = down_forward(mid_ref)

assert torch.equal(
    y_ref,
    original_full(x),
)

print("\n========== ISOLATED STAGE AUDIT ==========")

# Gate/Up includes quantization, CUTLASS and scaling.

gu_compiled = compile_run(
    gate_forward, x
)

gate_ok = report(
    "GATE_UP_COMPILED",
    gu_compiled,
    gu_ref,
)

# Isolate only SwiGLU on identical input.

mid_compiled = compile_run(
    activation, gu_ref
)

activation_ok = report(
    "SWIGLU_COMPILED",
    mid_compiled,
    mid_ref,
)

# Isolate quantization on identical input.

q_compiled, s_compiled = compile_run(
    quant_mid,
    mid_ref,
)

quant_ok = report(
    "QUANT_INT8_COMPILED",
    q_compiled,
    q_ref,
)

scale_ok = report(
    "QUANT_SCALE_COMPILED",
    s_compiled,
    s_ref,
)

# Isolate Down using the exact reference activation.

down_compiled = compile_run(
    down_forward,
    mid_ref,
)

down_ok = report(
    "DOWN_COMPILED",
    down_compiled,
    y_ref,
)

# Observe how activation differences propagate.
# Use eager quantization here to isolate input effects.

q_changed, s_changed = quant_mid(
    mid_compiled
)

report(
    "INT8_AFTER_CHANGED_SWIGLU",
    q_changed,
    q_ref,
)

report(
    "SCALE_AFTER_CHANGED_SWIGLU",
    s_changed,
    s_ref,
)

report(
    "DOWN_AFTER_CHANGED_SWIGLU",
    down_forward(mid_compiled),
    y_ref,
)

print("\n========== REPRODUCE ORIGINAL FAILURE ==========")

original_result = compile_run(
    original_full,
    x,
)

original_ok = report(
    "ORIGINAL_FULL_COMPILED",
    original_result,
    y_ref,
)

# ============================================================
# Test precision-emulation config independently.
# This does NOT change the final runtime configuration.
# ============================================================

if hasattr(
    torch._inductor.config,
    "emulate_precision_casts",
):

    print(
        "\n========== PRECISION CONFIG PROBE =========="
    )

    with torch._inductor.config.patch(
        {"emulate_precision_casts": True}
    ):

        emulated = compile_run(
            original_full,
            x,
        )

        report(
            "PRECISION_EMULATION_FULL",
            emulated,
            y_ref,
        )

    torch._dynamo.reset()

# ============================================================
# Verify the new custom operator contract.
# ============================================================

print("\n========== STRICT SWIGLU OPCHECK ==========")

op = (
    torch.ops.hybrid_mlp
    .strict_swiglu.default
)

opcheck = torch.library.opcheck(
    op,
    (gu_ref,),
    test_utils=(
        "test_schema",
        "test_faketensor",
        "test_aot_dispatch_dynamic",
    ),
    raise_exception=True,
)

assert all(
    value == "SUCCESS"
    for value in opcheck.values()
)

print("STRICT_SWIGLU_OPCHECK_PASS", opcheck)

strict_eager_ok = report(
    "STRICT_SWIGLU_EAGER",
    strict_swiglu(gu_ref),
    mid_ref,
)

strict_compiled_mid = compile_run(
    strict_swiglu,
    gu_ref,
)

strict_mid_ok = report(
    "STRICT_SWIGLU_COMPILED",
    strict_compiled_mid,
    mid_ref,
)

print("\n========== STRICT FULL MLP PROBE ==========")

strict_result = compile_run(
    strict_full,
    x,
)

strict_full_ok = report(
    "STRICT_FULL_COMPILED",
    strict_result,
    y_ref,
)

# Preserve evidence even when the strict path fails.

diagnosis = {
    "isolated_gate_exact": gate_ok,
    "isolated_activation_exact": activation_ok,
    "isolated_quant_exact": quant_ok,
    "isolated_scale_exact": scale_ok,
    "isolated_down_exact": down_ok,
    "original_full_exact": original_ok,
    "strict_full_exact": strict_full_ok,
    "strict_activation_opcheck": opcheck,
    "records": records,
}

Path("precision_diagnosis.json").write_text(
    json.dumps(diagnosis, indent=2)
)

if (
    gate_ok
    and quant_ok
    and scale_ok
    and down_ok
    and not activation_ok
    and not original_ok
    and strict_full_ok
):

    print(
        "DIAGNOSIS: isolated SwiGLU difference "
        "and strict boundary repair confirmed"
    )

else:

    print(
        "DIAGNOSIS: see individual stage records; "
        "do not infer a unique root cause"
    )

assert strict_eager_ok
assert strict_mid_ok
assert strict_full_ok

print("STRICT_FULL_EXACT_PASS")

gc.collect()

torch.cuda.synchronize()

print("PRECISION_DIAGNOSTICS_PASS")

