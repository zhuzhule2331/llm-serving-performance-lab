"""TP2 MLP shape algebra and rank-local quantization bookkeeping.

This module does not import torch and does not allocate GPU memory.
"""

from __future__ import annotations

from dataclasses import dataclass

# Qwen3-VL-8B text MLP:
# gate_up_proj is a fused column-parallel projection; down_proj is row-parallel.
GATE_UP_FULL = (24576, 4096)
GATE_UP_LOCAL = (12288, 4096)
DOWN_FULL = (4096, 12288)
DOWN_LOCAL = (4096, 6144)


@dataclass(frozen=True)
class TP2Shapes:
    gate_up_full: tuple[int, int] = GATE_UP_FULL
    gate_up_local: tuple[int, int] = GATE_UP_LOCAL
    down_full: tuple[int, int] = DOWN_FULL
    down_local: tuple[int, int] = DOWN_LOCAL
    layers: int = 36

    def projections_per_rank(self) -> int:
        """Gate/Up fused projection + Down projection for every layer."""
        return self.layers * 2

    def local_weight_elements(self) -> int:
        return self.layers * (
            self.gate_up_local[0] * self.gate_up_local[1]
            + self.down_local[0] * self.down_local[1]
        )

    def local_int8_weight_bytes(self) -> int:
        return self.local_weight_elements()

    def local_scale_elements(self) -> int:
        """One FP32 scale per output row for every local projection."""
        return self.layers * (self.gate_up_local[0] + self.down_local[0])


def tp2_shapes() -> TP2Shapes:
    return TP2Shapes()


def scale_equivalence_note() -> str:
    """The reason TP2 Down scales are not globally equivalent to TP1."""
    return (
        "Gate/Up partitions split output rows, so each local output row keeps "
        "its original output-channel scale. Down partitions split the K "
        "dimension: each rank sees a different half of the input activation "
        "and its local per-token maximum, so its activation scale and weight "
        "scale are not numerically identical to a single global Down scale. "
        "The outer row-parallel AllReduce restores the full output, but it "
        "does not undo the rank-local quantization error."
    )
