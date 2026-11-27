"""vLLM general plugin loaded independently in API and EngineCore processes."""
import hashlib
import json
import os
from pathlib import Path
import re

PROJECTIONS = {"gate_up_proj": (24576, 4096), "down_proj": (4096, 12288)}
PREFIX = re.compile(r"(?:^|\.)language_model(?:\.model)?\.layers\.(\d+)\.mlp\.(gate_up_proj|down_proj)$")


def projection_id(prefix, layers):
    match = PREFIX.search(prefix)
    if match and int(match[1]) in layers:
        return int(match[1]), match[2]
    return None


def register():
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from .runtime.weights import quantize_weight

    arm = os.environ["REPRO_BACKEND"]
    if arm not in ("b2", "b4", "b5"):
        raise RuntimeError(f"Unknown backend {arm}")
    cls = UnquantizedLinearMethod
    installed = getattr(cls, "_qwen3vl_repro_backend", None)
    if installed == arm:
        return
    if installed is not None or getattr(cls, "_w8_pilot_installed", False):
        raise RuntimeError("Conflicting W8 plugin already registered")

    layers = frozenset(json.loads(os.environ["REPRO_LAYERS"]))
    original_post = cls.process_weights_after_loading
    original_apply = cls.apply

    def post(self, layer):
        result = original_post(self, layer)
        prefix = str(getattr(layer, "prefix", ""))
        selected = projection_id(prefix, layers)
        if selected is None:
            return result
        _, kind = selected
        w = layer.weight.detach()
        if w.device.type != "cuda" or w.dtype != torch.bfloat16 or tuple(w.shape) != PROJECTIONS[kind]:
            raise RuntimeError(f"Unexpected projection metadata for {prefix}")
        if getattr(layer, "bias", None) is not None:
            raise RuntimeError(f"Biased projection is unsupported: {prefix}")
        q, s = quantize_weight(w)
        layer.register_buffer("_w8_pilot_q", q, persistent=False)
        layer.register_buffer("_w8_pilot_s", s, persistent=False)
        layer.weight = torch.nn.Parameter(torch.empty_like(w, device="meta"), requires_grad=False)
        print(f"[QWEN3VL-REPRO] pid={os.getpid()} backend={arm} RELEASED {prefix}", flush=True)
        return result

    def apply(self, layer, x, bias=None):
        if not hasattr(layer, "_w8_pilot_q"):
            return original_apply(self, layer, x, bias)
        if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or bias is not None:
            raise RuntimeError("W8 projection requires rank-2 CUDA BF16 without bias")
        from .runtime.dynamic import project
        return project(x, layer._w8_pilot_q, layer._w8_pilot_s)

    if arm != "b2":
        # The archived adapter reads this flag at installation time.
        os.environ["MLP_W8_LAYER_IDS"] = ",".join(map(str, sorted(layers)))
        from .runtime.hybrid_adapter import install_forward
        install_forward()

    cls.process_weights_after_loading = post
    cls.apply = apply
    cls._qwen3vl_repro_backend = arm
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"[QWEN3VL-REPRO] pid={os.getpid()} backend={arm} REGISTERED sha256={digest}", flush=True)
