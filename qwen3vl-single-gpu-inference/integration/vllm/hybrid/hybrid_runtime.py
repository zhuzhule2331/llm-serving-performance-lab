
import json
from pathlib import Path

import torch

import w8a8_common as a8

from profile_common import (
    v6_backend,
    launch_c,
)

from fusion_backend import fused_gate_up


H = 4096
I = 12288
G = 24576

DEVICE = torch.device("cuda:0")


def require(condition, message):

    if not condition:
        raise ValueError(message)


class Dispatcher:

    def __init__(self, policy_path=None):

        path = (
            Path(policy_path)
            if policy_path is not None
            else Path(__file__).with_name(
                "runtime_policy.json"
            )
        )

        self.config = json.loads(
            path.read_text()
        )

        self.policy = {
            int(k): v
            for k, v in
            self.config["policy"].items()
        }

    def select(self, m):

        require(
            isinstance(m, int)
            and 1 <= m <= self.config["max_m"],
            f"Unsupported M={m}"
        )

        return self.policy.get(
            m,
            self.config["fallback"],
        )


def empty(shape, dtype):

    return torch.empty(
        shape,
        dtype=dtype,
        device=DEVICE,
    )


class MLPWeights:

    def __init__(self, wgq, wgs, wdq, wds):

        self.wgq = wgq
        self.wgs = wgs
        self.wdq = wdq
        self.wds = wds

        specs = (
            (wgq, (G, H), torch.int8),
            (wgs, (G,), torch.float32),
            (wdq, (H, I), torch.int8),
            (wds, (H,), torch.float32),
        )

        for tensor, shape, dtype in specs:

            require(
                tensor.shape == shape
                and tensor.dtype == dtype
                and tensor.device == DEVICE
                and tensor.is_contiguous(),
                "Invalid quantized weight tensor",
            )


class MLPPlan:
    """
    A prepared, stream-owned execution plan.

    External x/out addresses may change between
    eager invocations.

    CUDA Graph replay still uses captured addresses.

    Plans must not be used concurrently.
    """

    def __init__(
        self,
        weights,
        dispatcher,
        m,
        method=None,
    ):

        require(
            not torch.cuda.is_current_stream_capturing(),
            "Prepare outside CUDA Graph capture",
        )

        self.weights = weights
        self.m = m

        selected = dispatcher.select(m)

        self.method = (
            selected if method is None
            else method
        )

        self.stream = (
            torch.cuda.current_stream()
        )

        self.stream_id = (
            self.stream.cuda_stream
        )

        self.closed = False
        self.runners = {}

        self.mid = empty(
            (m, I), torch.bfloat16
        )

        if self.method == "A16_V7":

            require(
                m == 1,
                "V7 requires M=1",
            )

            return

        require(
            self.method in {
                "A8_" + g + d
                for g in "TSL"
                for d in "TSL"
            },
            f"Unknown method {self.method}",
        )

        self.gu = empty(
            (m, G), torch.bfloat16
        )

        self.act = empty(
            (m, I), torch.bfloat16
        )

        self.xq = empty(
            (m, H), torch.int8
        )

        self.xs = empty(
            (m,), torch.float32
        )

        self.mq = empty(
            (m, I), torch.int8
        )

        self.ms = empty(
            (m,), torch.float32
        )

        self.gd = None
        self.dd = None

        gate, down = self.method[-2:]

        names = {
            "S": "CUTLASS_SMALL",
            "L": "CUTLASS_LARGE",
        }

        # Allocate INT32 temporary buffers only
        # when the selected path needs them.

        if gate != "T":

            self.gd = empty(
                (m, G), torch.int32
            )

            self.runners["G"] = (
                a8.CutlassRunner(
                    names[gate],
                    self.xq,
                    weights.wgq,
                    self.gd,
                )
            )

        if down != "T":

            self.dd = empty(
                (m, H), torch.int32
            )

            self.runners["D"] = (
                a8.CutlassRunner(
                    names[down],
                    self.mq,
                    weights.wdq,
                    self.dd,
                )
            )

    def check_io(self, x, out):

        require(
            not self.closed,
            "Plan has been closed",
        )

        require(
            torch.cuda.current_stream().cuda_stream
            == self.stream_id,
            "Plan used on a different CUDA stream",
        )

        for t in (x, out):

            require(
                t.shape == (self.m, H),
                "Invalid input/output shape",
            )

            require(
                t.dtype == torch.bfloat16,
                "Expected BF16",
            )

            require(
                t.device == DEVICE,
                "Expected cuda:0",
            )

            require(
                t.is_contiguous(),
                "Expected contiguous tensor",
            )

            require(
                not t.requires_grad,
                "Inference-only plan",
            )

        # Reject overlapping external buffers.

        size = x.numel() * x.element_size()

        xp = x.data_ptr()
        yp = out.data_ptr()

        require(
            xp + size <= yp
            or yp + size <= xp,
            "Input/output buffers overlap",
        )

    def linear(
        self,
        projection,
        code,
        source,
        aq,
        sx,
        wq,
        sw,
        tmp,
        out,
    ):

        a8.quantize_x(
            source, aq, sx
        )

        if code == "T":

            a8.run_triton(
                aq, wq, sx, sw,
                out, True,
            )

        else:

            self.runners[projection].run()

            a8.epilogue(
                tmp, sx, sw, out
            )

    def forward_into(self, x, out):

        self.check_io(x, out)

        w = self.weights

        if self.method == "A16_V7":

            fused_gate_up(
                x,
                w.wgq,
                w.wgs,
                self.mid,
            )

            v6_backend(
                self.mid,
                w.wdq,
                w.wds,
                out[0],
                2,
                launcher=launch_c,
            )

            return out

        gate, down = self.method[-2:]

        self.linear(
            "G", gate,
            x,
            self.xq, self.xs,
            w.wgq, w.wgs,
            self.gd, self.gu,
        )

        # Preserve the original BF16 intermediate
        # semantics, using explicit output buffers.

        torch.ops.aten.silu.out(
            self.gu[:, :I],
            out=self.act,
        )

        torch.mul(
            self.act,
            self.gu[:, I:],
            out=self.mid,
        )

        self.linear(
            "D", down,
            self.mid,
            self.mq, self.ms,
            w.wdq, w.wds,
            self.dd, out,
        )

        return out

    def scratch_bytes(self):

        return sum(
            v.numel() * v.element_size()
            for v in vars(self).values()
            if isinstance(v, torch.Tensor)
        )

    def close(self):

        if self.closed:
            return

        require(
            not torch.cuda.is_current_stream_capturing(),
            "Close outside CUDA Graph capture",
        )

        # Caller must destroy all graphs referencing
        # this plan before closing it.

        self.stream.synchronize()

        for runner in self.runners.values():
            runner.close()

        self.runners.clear()

        self.closed = True

        # Release references to temporary tensors.

        for name, value in list(vars(self).items()):

            if isinstance(value, torch.Tensor):

                setattr(self, name, None)

        self.weights = None

