"""Teaching implementation of the R7 in-flight cost router.

The historical supervisor used:
    cost = 1 + prompt_tokens / 512
and routed to the replica with the smallest sum of in-flight costs.
This module is a CPU-only reference, not the original server scheduler.
"""

from __future__ import annotations


def request_cost(prompt_tokens: int | float) -> float:
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be non-negative")
    return 1.0 + float(prompt_tokens) / 512.0


def choose_replica(
    inflight_costs: list[float],
    costs: list[float],
    ports: list[int],
) -> dict:
    """Choose the replica with the smallest existing in-flight cost.

    ``costs`` is the set of active request costs per replica; ``ports`` gives
    the caller-visible replica IDs. The tie-break is deterministic by port.
    """
    if not inflight_costs or len(inflight_costs) != len(ports):
        raise ValueError("inflight_costs and ports must have equal nonzero length")
    if len(costs) != len(inflight_costs):
        raise ValueError("costs must contain one list per replica")
    totals = [sum(group) for group in costs]
    index = min(range(len(ports)), key=lambda i: (totals[i], ports[i]))
    return {
        "port": ports[index],
        "inflight_cost": totals[index],
        "all_costs": totals,
        "semantics": "DYNAMIC_INFLIGHT_COST_NOT_KV_CACHE_AWARE",
    }


def release(costs: list[float], amount: float) -> None:
    """Remove a completed request cost; fail loudly rather than drift silently."""
    if amount not in costs:
        raise ValueError("request cost not found")
    costs.remove(amount)
