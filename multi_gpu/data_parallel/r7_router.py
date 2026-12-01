"""Cleaned CPU port of the actual R7 client routing decision.

This is not the server scheduler and it does not perform HTTP requests. It preserves
the routing semantics of the R7 supervisor's ``r7_wave`` function:

* RR uses ``ports[i % len(ports)]`` as the preferred port;
* COST computes ``1 + prompt_tokens / 512`` per request;
* the selected port minimises ``(active_cost, port != preferred, ports.index(port))``;
* the request cost is added before the call and removed in a ``finally`` block.

The historical run used a lock around the read-modify-write of the active-cost ledger.
A caller that uses this helper from threads must hold the same kind of lock.

The classifier is **not** KV-cache-aware: it does not read KV occupancy, waiting
queues, prefix locality, or vision-encoder cost. See ``docs/dp_serving_scheduler.md``.
"""

from __future__ import annotations

from typing import Iterable, MutableSequence

# Frozen labels make it hard to accidentally promote this to a KV-aware router.
ROUTER_SEMANTICS = "R7_CLIENT_INFLIGHT_COST_NOT_KV_CACHE_AWARE"
SOURCE_FUNCTION = "mg04_supervisor.py::r7_wave"


def request_cost(prompt_tokens: int | float) -> float:
    """Return the actual R7 cost formula for one request."""
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be non-negative")
    return 1.0 + float(prompt_tokens) / 512.0


def select_route(
    ports: Iterable[int],
    active_cost: MutableSequence[float],
    preferred: int,
    weight: float,
    use_costs: bool,
) -> int:
    """Select a port and add ``weight`` to its active-cost ledger.

    ``active_cost`` is the per-wave in-flight ledger, indexed in the same order as
    ``ports``. The caller is responsible for holding the lock and for releasing the
    cost after the request completes.
    """
    port_list = list(ports)
    if len(port_list) != len(active_cost):
        raise ValueError("ports and active_cost must have equal length")
    if preferred not in port_list:
        raise ValueError("preferred must be one of ports")
    if weight <= 0:
        raise ValueError("weight must be positive")

    if use_costs:
        chosen = min(
            port_list,
            key=lambda port: (
                active_cost[port_list.index(port)],
                port != preferred,
                port_list.index(port),
            ),
        )
    else:
        chosen = preferred

    active_cost[port_list.index(chosen)] += weight
    return chosen


def release_route(
    ports: Iterable[int],
    active_cost: MutableSequence[float],
    port: int,
    weight: float,
) -> None:
    """Remove a completed request's cost without silently clamping drift."""
    port_list = list(ports)
    if port not in port_list:
        raise ValueError("port must be one of ports")
    index = port_list.index(port)
    active_cost[index] -= weight
    if active_cost[index] < -1e-12:
        raise ValueError("active cost would become negative")
    if abs(active_cost[index]) <= 1e-12:
        active_cost[index] = 0.0


def is_kv_cache_aware() -> bool:
    """The historical router did not inspect KV-cache state."""
    return False
