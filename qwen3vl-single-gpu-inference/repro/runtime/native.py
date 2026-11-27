"""Slim ctypes bindings for the archived V7, V6C, and CUTLASS implementations."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path

import torch

from ..abi import ABI, filename


@lru_cache(maxsize=None)
def load_library(name):
    path = Path(os.environ["REPRO_LIB_DIR"]) / filename(name)
    lib = C.CDLL(str(path.resolve()))
    for symbol, (restype, argtypes) in ABI[name].items():
        function = getattr(lib, symbol)
        function.restype = restype
        function.argtypes = argtypes
    return lib


def current_stream():
    return torch.cuda.current_stream().cuda_stream


def fused_gate_up(x, q, s, mid):
    status = load_library("w8_v7").w8_v7_launch(
        x.data_ptr(), q.data_ptr(), s.data_ptr(), mid.data_ptr(), current_stream()
    )
    if status:
        raise RuntimeError(f"V7 launch failed with CUDA status {status}")


def v6c_down(x, q, s, out):
    n, k = q.shape
    status = load_library("w8_v6c").w8_v6c_launch(
        x.data_ptr(), q.data_ptr(), s.data_ptr(), out.data_ptr(), n, k, 2, current_stream()
    )
    if status:
        raise RuntimeError(f"V6C launch failed with CUDA status {status}")


class CutlassRunner:
    def __init__(self, method, aq, wq, out):
        self.library = load_library("cutlass_int8")
        self.refs = (aq, wq, out)
        m, k = aq.shape
        n = wq.shape[0]
        kind = 0 if method == "CUTLASS_LARGE" else 1
        error = C.c_int(-999)
        self.handle = self.library.gemm_create(
            kind, m, n, k, aq.data_ptr(), wq.data_ptr(), out.data_ptr(), current_stream(), C.byref(error)
        )
        if not self.handle or error.value:
            self.close()
            raise RuntimeError(f"{method} create failed for {(m, n, k)} with status {error.value}")

    def run(self):
        status = self.library.gemm_run(self.handle, current_stream())
        if status:
            raise RuntimeError(f"CUTLASS run failed with status {status}")

    def close(self):
        if self.handle:
            self.library.gemm_destroy(self.handle)
            self.handle = None
