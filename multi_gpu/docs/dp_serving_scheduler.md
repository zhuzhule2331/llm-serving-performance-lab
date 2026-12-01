# Data-Parallel Serving and Scheduling

## Two independent replicas

DP2 runs two full Qwen3-VL vLLM instances. A client router selects a replica per request.
The replicas do not share KV cache, so moving a request does not move or reuse another
replica's cached prefix.

## Round robin

`ports[i % 2]` is simple and deterministic. On a fixed mixed workload it can send an image
burst to one replica and create avoidable imbalance.

## In-flight cost routing

The actual R7 code is in the public supervisor reference and is excerpted verbatim in
`data_parallel/r7_router_excerpt.py.txt`; `data_parallel/r7_router.py` is a cleaned CPU
port of the same decision.

Each request gets:

```text
cost = 1 + prompt_tokens / 512
```

The wave initialises a per-replica `active` ledger to zero. For each request:

```text
preferred = ports[i % len(ports)]
port = min(ports, key=(active[p], p != preferred, ports.index(p)))   # if costs enabled
active[port] += cost
try: send request
finally: active[port] -= cost
```

The actual tie-break is not just `(sum, port)`: when costs are equal it prefers the
round-robin port, and the ledger is reset at every wave. The teaching implementation
`cost_router.py` deliberately uses the simpler `(sum, port)` tie-break, so it is not a
byte-for-byte scheduler port.

The cost values come from mixed sources: historical server-observed token counts for old
samples, tokenizer counts for new text, and the median old image cost for new images.
The image value is an explicit proxy, not measured new-image tokens. The public summary
is `data_parallel/route_cost_summary.json`.

The implementation is a client-side heuristic; it is **not** a KV-cache-aware or
queue-aware router. A KV-aware router would need cache occupancy, block availability,
active sequence count, prefix locality, and likely vision-encoder cost. None of those are
part of this formula.

## R7 observations

| Workload | C | RR G32 | COST G32 | Interpretation |
|---|---:|---:|---:|---|
| mixed | 32 | 239.45 tok/s | 266.25 tok/s | +11.2% throughput in this protocol |
| long | 32 | 138.79 tok/s | 165.10 tok/s | +19.0% in this protocol |
| image | 32 | 229.05 tok/s | 266.34 tok/s | +16.3% in this protocol |
| text | 64 | 509.06 tok/s | 495.17 tok/s | RR higher; no universal win |

The 16/20 dual-wave gate passed only 5/16 combinations for COST vs RR. The 11.2%
mixed-C=32 gain must not be generalized to all loads; C=128 was not universally faster.
The 509.06 vs 347.05 single-card comparison is a same-R7-protocol saturation observation,
not a cross-experiment speedup.

## Limits

- no continuous open-loop arrival-rate sweep;
- no KV-cache-aware state;
- no vision-encoder cost model;
- no fairness/SLO guarantee beyond the recorded two-wave gate;
- no claim that COST supersedes RR.
