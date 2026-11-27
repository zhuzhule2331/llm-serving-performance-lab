
import itertools
import os
import re
import threading

import torch


_INSTALLED = False

_COUNTER = itertools.count(1)

_ACTIVE = threading.local()

_GRAPH_IDS = {}


def emit(message):

    print(
        f"[HYBRID-GRAPH] pid={os.getpid()} {message}",
        flush=True,
    )


def record_dispatch(x, wg, wd, method):

    if not torch.cuda.is_current_stream_capturing():
        return

    graph_id = getattr(_ACTIVE, "graph_id", None)

    if graph_id is None:

        raise RuntimeError(
            "CUDA capture detected without an audited graph ID"
        )

    emit(
        f"MLP graph={graph_id} "
        f"m={int(x.shape[0])} "
        f"method={method} "
        f"wg={wg.data_ptr()} "
        f"wd={wd.data_ptr()}"
    )


def install():

    global _INSTALLED

    if _INSTALLED:
        return

    from vllm.model_executor.layers.linear import (
        UnquantizedLinearMethod,
    )

    cls = UnquantizedLinearMethod

    original_post = cls.process_weights_after_loading

    prefix_pattern = re.compile(
        r"(?:^|\.)language_model"
        r"(?:\.model)?"
        r"\.layers\.(\d+)\.mlp\."
        r"(gate_up_proj|down_proj)$"
    )

    def audited_post(self, layer):

        result = original_post(self, layer)

        prefix = str(
            getattr(layer, "prefix", "")
        )

        match = prefix_pattern.search(prefix)

        if match is not None:

            layer_id = int(match.group(1))
            projection = match.group(2)

            assert hasattr(layer, "_w8_pilot_q")
            assert hasattr(layer, "_w8_pilot_s")

            q = layer._w8_pilot_q
            s = layer._w8_pilot_s

            assert q.dtype == torch.int8
            assert s.dtype == torch.float32
            assert q.is_contiguous()
            assert s.is_contiguous()
            assert q.device.type == "cuda"
            assert s.device == q.device
            assert layer.weight.device.type == "meta"

            if projection == "gate_up_proj":
                assert tuple(q.shape) == (24576, 4096)
                assert tuple(s.shape) == (24576,)
            else:
                assert tuple(q.shape) == (4096, 12288)
                assert tuple(s.shape) == (4096,)

            size = (
                q.numel() * q.element_size()
                + s.numel() * s.element_size()
            )

            emit(
                f"WEIGHT layer={layer_id} "
                f"projection={projection} "
                f"q={q.data_ptr()} "
                f"bytes={size} meta=1"
            )

        return result

    cls.process_weights_after_loading = audited_post

    graph_cls = torch.cuda.CUDAGraph

    original_begin = graph_cls.capture_begin
    original_end = graph_cls.capture_end
    original_replay = graph_cls.replay

    def capture_begin(self, *args, **kwargs):

        if getattr(_ACTIVE, "graph_id", None) is not None:

            raise RuntimeError(
                "Unexpected nested CUDA Graph capture"
            )

        result = original_begin(
            self, *args, **kwargs
        )

        graph_id = next(_COUNTER)

        _GRAPH_IDS[id(self)] = graph_id
        _ACTIVE.graph_id = graph_id

        emit(f"BEGIN graph={graph_id}")

        return result

    def capture_end(self, *args, **kwargs):

        graph_id = getattr(
            _ACTIVE, "graph_id", None
        )

        try:

            result = original_end(
                self, *args, **kwargs
            )

            if graph_id is not None:
                emit(f"END graph={graph_id}")

            return result

        finally:

            _ACTIVE.graph_id = None

    def replay(self, *args, **kwargs):

        result = original_replay(
            self, *args, **kwargs
        )

        graph_id = _GRAPH_IDS.get(id(self))

        if graph_id is not None:

            emit(f"REPLAY graph={graph_id}")

        return result

    graph_cls.capture_begin = capture_begin
    graph_cls.capture_end = capture_end
    graph_cls.replay = replay

    _INSTALLED = True

    emit("INSTALLED")

