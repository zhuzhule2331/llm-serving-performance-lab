
import os
import csv
import ctypes
import json
import time
import statistics as st
import subprocess

from datetime import datetime
from pathlib import Path

import torch

from backend_common import (
    cuda_backend,
    triton_backend,
    math_reference,
    compare,
)

from bench_common import load_projection


DEVICE = torch.device("cuda:0")

METHODS = (
    "TRITON",
    "V6C_W2",
    "V6D_BEST",
    "V6E_M0",
    "V6E_M1",
    "V6E_M2",
)

NODES = 10
BATCHES = 100
ROUNDS = 6

RAW = []
SUMMARY = []

torch.manual_seed(2026)
torch.cuda.manual_seed_all(2026)

assert torch.cuda.device_count() == 1
assert torch.cuda.get_device_capability(0) == (8, 6)


# ============================================================
# V6 C ABI binding
# ============================================================

lib = ctypes.CDLL(
    str(Path(__file__).resolve().with_name('libw8_v6.so').resolve())
)

launch = lib.w8_v6_launch

launch.argtypes = (
    [ctypes.c_void_p] * 4
    + [ctypes.c_int] * 3
    + [ctypes.c_void_p]
)

launch.restype = ctypes.c_int

lib_b = ctypes.CDLL(
    str(Path(__file__).resolve().with_name('libw8_v6b.so').resolve())
)

launch_b = lib_b.w8_v6b_launch
launch_b.argtypes = launch.argtypes
launch_b.restype = ctypes.c_int

lib_c = ctypes.CDLL(
    str(Path(__file__).resolve().with_name('libw8_v6c.so').resolve())
)

launch_c = lib_c.w8_v6c_launch
launch_c.argtypes = launch.argtypes
launch_c.restype = ctypes.c_int

occupancy_c = lib_c.w8_v6c_occupancy

occupancy_c.argtypes = [
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
]

occupancy_c.restype = ctypes.c_int

lib_d = ctypes.CDLL(
    str(Path(__file__).resolve().with_name('libw8_v6d.so').resolve())
)

launch_d = lib_d.w8_v6d_launch
launch_d.argtypes = launch.argtypes
launch_d.restype = ctypes.c_int

occupancy_d = lib_d.w8_v6d_occupancy
occupancy_d.argtypes = occupancy_c.argtypes
occupancy_d.restype = ctypes.c_int

lib_e = ctypes.CDLL(
    str(Path(__file__).resolve().with_name('libw8_v6e.so').resolve())
)

launch_e = lib_e.w8_v6e_launch
launch_e.argtypes = launch.argtypes
launch_e.restype = ctypes.c_int


def v6_backend(
    x, q, s, out, chunk,
    launcher=launch,
):

    n, k = q.shape

    assert k in (4096, 12288)
    if launcher is launch:
        assert chunk in (4, 8, 16)
    elif launcher is launch_e:
        assert chunk in (0, 1, 2)
    elif launcher is launch_d:
        assert chunk in (22, 42, 82, 44)
    else:
        assert chunk in (1, 2, 4, 8)

    assert x.shape == (1, k)
    assert s.shape == out.shape == (n,)

    assert x.dtype == torch.bfloat16
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    assert out.dtype == torch.bfloat16

    assert all(
        t.device == DEVICE
        and t.is_contiguous()
        for t in (x, q, s, out)
    )

    stream = torch.cuda.current_stream(DEVICE)

    status = launcher(
        x.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        out.data_ptr(),
        n,
        k,
        chunk,
        stream.cuda_stream,
    )

    if status:
        raise RuntimeError(
            f"V6 launch error: {status}"
        )


# ============================================================
# Capture fixed-size graph
# ============================================================
