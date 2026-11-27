
import os
import sys
import json
import ctypes
from pathlib import Path

import torch
import triton

from safetensors import safe_open


ROOT = Path(os.environ["PERF_ROOT"])
MODEL = Path(os.environ["MODEL_ROOT"])
HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from exp015_dual_path import w8_decode


assert torch.cuda.device_count() == 1

torch.cuda.set_device(0)

torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0))
print("Torch:", torch.__version__)
print("Torch CUDA:", torch.version.cuda)
print("Triton:", triton.__version__)

assert torch.cuda.get_device_capability(0) == (8, 6)


# ============================================================
# Load CUDA shared library
# ============================================================

lib = ctypes.CDLL(str(HERE / "libw8_backend.so"))

launch = lib.w8_launch

launch.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
]

launch.restype = ctypes.c_int

print("CUDA shared library: PASS")


# ============================================================
# Unified CUDA backend
# ============================================================

def cuda_backend(x, q, s, out, version):

    assert x.dtype == torch.bfloat16
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    assert out.dtype == torch.bfloat16

    assert all(
        t.is_cuda and t.is_contiguous()
        for t in (x, q, s, out)
    )

    assert all(
        t.device == x.device
        for t in (q, s, out)
    )

    n, k = q.shape

    assert x.shape == (1, k)
    assert s.shape == (n,)
    assert out.shape == (n,)

    assert version in (3, 5)

    stream = torch.cuda.current_stream(x.device)

    status = launch(
        x.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        out.data_ptr(),
        n,
        k,
        version,
        stream.cuda_stream,
    )

    if status != 0:
        raise RuntimeError(
            f"CUDA launch failed: error={status}"
        )


# ============================================================
# Original Triton backend
# ============================================================

def triton_backend(x, q, s, out):

    n, k = q.shape

    w8_decode[(triton.cdiv(n, 4),)](
        x, q, s, out,
        n, k, 4, 1024,
        num_warps=4,
    )


# ============================================================
# Match production weight quantization
# ============================================================

def quantize(w):

    n, k = w.shape

    q = torch.empty(
        (n, k),
        dtype=torch.int8,
        device=w.device,
    )

    s = torch.empty(
        n,
        dtype=torch.float32,
        device=w.device,
    )

    for start in range(0, n, 128):

        end = min(start + 128, n)

        block = w[start:end].float()

        scale = (
            block.abs().amax(dim=1)
            .clamp_min(1e-8)
            / 127.0
        )

        q[start:end].copy_(
            torch.round(block / scale[:, None])
            .clamp(-127, 127)
            .to(torch.int8)
        )

        s[start:end].copy_(scale)

    return q, s


# ============================================================
# FP64 accumulation reference
# ============================================================

def math_reference(x, q, s):

    values = []

    xd = x.reshape(-1).double()

    for start in range(0, q.shape[0], 128):

        end = min(start + 128, q.shape[0])

        acc = q[start:end].double() @ xd

        y = (
            acc.float() * s[start:end]
        ).to(torch.bfloat16)

        values.append(y)

    return torch.cat(values)


# ============================================================
# Accuracy metrics
# ============================================================

def compare(name, actual, reference):

    a = actual.float()
    r = reference.float()

    assert a.shape == r.shape
    assert torch.isfinite(a).all().item()
    assert torch.isfinite(r).all().item()

    diff = a - r

    rel = (
        diff.norm()
        / r.norm().clamp_min(1e-12)
    ).item()

    maximum = diff.abs().max().item()

    exact = (a == r).sum().item()

    cosine = torch.nn.functional.cosine_similarity(
        a.reshape(1, -1),
        r.reshape(1, -1),
    ).item()

    print(
        f"{name}: "
        f"rel_L2={rel:.9f} "
        f"max_abs={maximum:.8f} "
        f"exact={exact}/{a.numel()} "
        f"cosine={cosine:.9f}"
    )

    return {
        "rel_l2": rel,
        "max_abs": maximum,
        "exact": exact,
        "count": a.numel(),
        "cosine": cosine,
    }


# ============================================================
# Shared tensor comparison
# ============================================================

records = []


def validate_case(name, x, q, s, bf16_ref=None):

    n, k = q.shape

    print(f"\n===== {name}: N={n} K={k} =====")

    ref = math_reference(x, q, s)

    default = torch.cuda.default_stream(device)

    auxiliary = torch.cuda.Stream(device=device)

    for stream_name, stream in [
        ("DEFAULT", default),
        ("NON_DEFAULT", auxiliary),
    ]:

        # Ensure input preparation is complete on this stream.
        stream.wait_stream(
            torch.cuda.current_stream(device)
        )

        with torch.cuda.stream(stream):

            outputs = {
                key: torch.full(
                    (n,),
                    float("nan"),
                    dtype=torch.bfloat16,
                    device=device,
                )
                for key in ("TRITON", "CUDA_V3", "CUDA_V5")
            }

            triton_backend(
                x, q, s, outputs["TRITON"]
            )

            cuda_backend(
                x, q, s, outputs["CUDA_V3"], 3
            )

            cuda_backend(
                x, q, s, outputs["CUDA_V5"], 5
            )

        stream.synchronize()

        print("Stream:", stream_name)

        rec = {
            "case": name,
            "shape": [n, k],
            "stream": stream_name,
            "metrics": {},
        }

        for key, out in outputs.items():

            result = compare(
                key + " vs FP64",
                out,
                ref,
            )

            assert result["rel_l2"] <= 0.005

            rec["metrics"][key + "_vs_fp64"] = result

        for key in ("CUDA_V3", "CUDA_V5"):

            result = compare(
                key + " vs TRITON",
                outputs[key],
                outputs["TRITON"],
            )

            assert result["rel_l2"] <= 0.005

            rec["metrics"][key + "_vs_triton"] = result

        if bf16_ref is not None:

            for key, out in outputs.items():

                result = compare(
                    key + " vs BF16",
                    out,
                    bf16_ref,
                )

                # Quantization error is recorded separately
                # from backend implementation error.
                rec["metrics"][key + "_vs_bf16"] = result

        records.append(rec)

        del outputs

    del ref


# ============================================================
# Synthetic boundary tests
# ============================================================

@torch.inference_mode()
def test_synthetic():

    for n, k in [
        (5, 7),
        (37, 1031),
        (37, 1040),
    ]:

        x = torch.randn(
            (1, k),
            dtype=torch.bfloat16,
            device=device,
        )

        q = torch.randint(
            -127, 128,
            (n, k),
            dtype=torch.int8,
            device=device,
        )

        q[0].zero_()

        s = (
            torch.rand(n, device=device)
            * 0.01 + 0.001
        )

        validate_case(
            "SYNTHETIC",
            x.contiguous(),
            q.contiguous(),
            s.contiguous(),
        )


# ============================================================
# Read real checkpoint weights without loading full model
# ============================================================

index = json.loads(
    (MODEL / "model.safetensors.index.json")
    .read_text()
)

weight_map = index["weight_map"]


def load_weight(proj):

    suffix = f".layers.0.mlp.{proj}.weight"

    matches = [
        key for key in weight_map
        if key.endswith(suffix)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Unexpected checkpoint keys: {matches}"
        )

    key = matches[0]
    shard = MODEL / weight_map[key]

    print("[LOAD]", key)
    print("[SHARD]", shard.name)

    with safe_open(
        str(shard),
        framework="pt",
        device="cpu",
    ) as f:

        tensor = f.get_tensor(key)

    print(
        "[WEIGHT]",
        tuple(tensor.shape),
        tensor.dtype,
    )

    return tensor


@torch.inference_mode()
def test_real():

    for name in ("GATE_UP", "DOWN"):

        if name == "GATE_UP":

            gate = load_weight("gate_proj")
            up = load_weight("up_proj")

            w = torch.cat(
                (gate, up),
                dim=0,
            ).to(device=device, dtype=torch.bfloat16)

            del gate, up

            assert w.shape == (24576, 4096)

        else:

            w = load_weight(
                "down_proj"
            ).to(device=device, dtype=torch.bfloat16)

            assert w.shape == (4096, 12288)

        w = w.contiguous()

        n, k = w.shape

        x = torch.randn(
            (1, k),
            dtype=torch.bfloat16,
            device=device,
        ).contiguous()

        q, s = quantize(w)

        bf16_ref = (
            torch.nn.functional.linear(x, w)
            .reshape(-1)
        )

        print(
            "[QUANTIZED]",
            tuple(q.shape),
            q.dtype,
            s.dtype,
        )

        print(
            "[SCALE RANGE]",
            s.min().item(),
            s.max().item(),
        )

        validate_case(
            name,
            x,
            q,
            s,
            bf16_ref,
        )

        del w, x, q, s, bf16_ref

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

