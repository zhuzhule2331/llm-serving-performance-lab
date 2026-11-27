import os
import re

import torch

from .hybrid_entry import dispatch_mlp


PATTERN = re.compile(
    r"(?:^|\.)language_model"
    r"(?:\.model)?"
    r"\.layers\.(\d+)\.mlp"
    r"\.gate_up_proj$"
)


def install_forward():

    from vllm.model_executor.models.qwen2 import (
        Qwen2MLP,
    )

    from vllm.model_executor.models.qwen3 import (
        Qwen3MLP,
    )

    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
    )

    assert Qwen3MLP is Qwen2MLP

    cls = Qwen2MLP

    if getattr(
        cls, "_hybrid_forward_installed", False
    ):

        return

    target = os.getenv(
        "MLP_W8_LAYER_IDS", "0"
    )

    allowed = (
        None
        if target == "all"
        else {
            int(v.strip())
            for v in target.split(",")
            if v.strip()
        }
    )

    original_init = cls.__init__
    original_forward = cls.forward

    def patched_init(self, *args, **kwargs):

        original_init(self, *args, **kwargs)

        prefix = str(
            getattr(
                self.gate_up_proj,
                "prefix",
                "",
            )
        )

        match = PATTERN.search(prefix)

        selected = (
            match is not None
            and (
                allowed is None
                or int(match.group(1)) in allowed
            )
        )

        if selected:

            if get_tensor_model_parallel_world_size() != 1:

                raise RuntimeError(
                    "Hybrid pilot requires TP=1"
                )

            if (
                tuple(self.gate_up_proj.weight.shape)
                != (24576, 4096)
                or tuple(self.down_proj.weight.shape)
                != (4096, 12288)
            ):

                raise RuntimeError(
                    "Selected MLP has unsupported dimensions"
                )

            if (
                getattr(self.gate_up_proj, "bias", None)
                is not None
                or getattr(self.down_proj, "bias", None)
                is not None
            ):

                raise RuntimeError(
                    "Hybrid pilot requires bias-free MLP"
                )

        # Resolve layer selection only during
        # initialization, not on the hot path.

        self._hybrid_selected = bool(selected)

        if selected:

            print(
                "[MLP-W8-HYBRID] SELECTED",
                prefix,
                flush=True,
            )

    def patched_forward(self, x):

        if not getattr(
            self, "_hybrid_selected", False
        ):

            return original_forward(self, x)

        gate = self.gate_up_proj
        down = self.down_proj

        # Never silently fall back to BF16 here.
        # The original GPU weights may be Meta tensors.

        if not (
            hasattr(gate, "_w8_pilot_q")
            and hasattr(gate, "_w8_pilot_s")
            and hasattr(down, "_w8_pilot_q")
            and hasattr(down, "_w8_pilot_s")
        ):

            raise RuntimeError(
                "Hybrid selected layer has missing W8 buffers"
            )

        result = dispatch_mlp(
            x.contiguous(),
            gate._w8_pilot_q,
            gate._w8_pilot_s,
            down._w8_pilot_q,
            down._w8_pilot_s,
        )

        if os.getenv("MLP_W8_HYBRID_EAGER_AUDIT") == "1":

            from .hybrid_entry import select_backend

            match = PATTERN.search(str(gate.prefix))

            assert match is not None

            layer_id = int(match.group(1))

            m = int(x.shape[0])

            method = select_backend(m)

            if not getattr(self, "_resident_audited", False):

                tensors = (
                    gate._w8_pilot_q,
                    gate._w8_pilot_s,
                    down._w8_pilot_q,
                    down._w8_pilot_s,
                )

                assert gate.weight.device.type == "meta"
                assert down.weight.device.type == "meta"

                assert all(
                    t.device == x.device
                    for t in tensors
                )

                weight_bytes = sum(
                    t.numel() * t.element_size()
                    for t in tensors
                )

                assert weight_bytes == 151109632

                print(
                    f"[HYBRID-RESIDENT] "
                    f"layer={layer_id} "
                    f"bytes={weight_bytes} "
                    f"bf16_meta=1",
                    flush=True,
                )

                self._resident_audited = True

            print(
                f"[HYBRID-EXEC] "
                f"layer={layer_id} "
                f"m={m} "
                f"method={method}",
                flush=True,
            )

        return result

    cls.__init__ = patched_init
    cls.forward = patched_forward

    cls._hybrid_original_forward = original_forward
    cls._hybrid_forward_installed = True

    print(
        "[MLP-W8-HYBRID] FORWARD_REGISTERED",
        flush=True,
    )

