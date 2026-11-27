
import ctypes

from pathlib import Path

import torch

DEVICE = torch.device("cuda:0")

lib = ctypes.CDLL(
    str(Path(__file__).resolve().parent / "libw8_v7.so")
)

act = lib.swiglu_launch

act.argtypes = [ctypes.c_void_p] * 3
act.restype = ctypes.c_int

fused = lib.w8_v7_launch

fused.argtypes = [ctypes.c_void_p] * 5
fused.restype = ctypes.c_int


def check_tensor(t, shape, dtype):

    assert t.shape == shape, t.shape
    assert t.dtype == dtype, t.dtype
    assert t.device == DEVICE
    assert t.is_contiguous()


def swiglu_cuda(gu, mid):

    check_tensor(
        gu, (24576,), torch.bfloat16
    )

    check_tensor(
        mid, (1, 12288), torch.bfloat16
    )

    assert gu.data_ptr() != mid.data_ptr()

    stream = torch.cuda.current_stream(DEVICE)

    status = act(
        gu.data_ptr(),
        mid.data_ptr(),
        stream.cuda_stream,
    )

    if status:
        raise RuntimeError(
            f"swiglu launch error: {status}"
        )


def fused_gate_up(x, q, s, mid):

    check_tensor(
        x, (1, 4096), torch.bfloat16
    )

    check_tensor(
        q, (24576, 4096), torch.int8
    )

    check_tensor(
        s, (24576,), torch.float32
    )

    check_tensor(
        mid, (1, 12288), torch.bfloat16
    )

    assert all(
        mid.data_ptr() != t.data_ptr()
        for t in (x, q, s)
    )

    stream = torch.cuda.current_stream(DEVICE)

    status = fused(
        x.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        mid.data_ptr(),
        stream.cuda_stream,
    )

    if status:
        raise RuntimeError(
            f"V7 launch error: {status}"
        )

