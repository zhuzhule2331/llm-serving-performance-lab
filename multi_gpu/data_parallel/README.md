# Data Parallel DP2

Two independent vLLM instances each hold a full replica. The client chooses the replica; KV
cache is not shared.

## Routing modes

- **RR:** `ports[i % 2]`, deterministic and simple.
- **COST:** per-request `cost = 1 + prompt_tokens / 512`; choose the replica with the
  smallest sum of in-flight request costs. The cost is released on completion.

`cost_router.py` is an independent CPU teaching implementation. `r7_router.py` is a
cleaned CPU port of the actual R7 decision semantics, and
`r7_router_excerpt.py.txt` is a verbatim excerpt from the public R7 supervisor:

```text
r7_wave:  selected[i] -> weight=costs.get(id, 1.)
          with lock:
              preferred=ports[i%len(ports)]
              port=min(ports, key=(active[p], p!=preferred, ports.index(p)))
              active[port]+=weight
          finally: active[port]-=weight
```

The teaching implementation uses the simpler tie-break `(total, port)`. The actual R7
tie-break prefers the round-robin port when active costs are equal, and the actual
ledger is reset at the start of each wave. Neither implementation reads KV occupancy,
prefix locality, queue depth, or vision-encoder cost.

The R7 cost source is mixed: historical server-observed prompt-token costs for old
samples, tokenizer counts for new text, and the median old image cost for new images.
The new-image value is an explicit proxy, not measured new-image tokens. The public
summary is [`route_cost_summary.json`](route_cost_summary.json).

## R7 observations

| Workload | C | RR G32 | COST G32 |
|---|---:|---:|---:|
| mixed | 32 | 239.45 | 266.25 tok/s |
| long | 32 | 138.79 | 165.10 tok/s |
| image | 32 | 229.05 | 266.34 tok/s |
| text | 64 | 509.06 | 495.17 tok/s |

COST is workload-dependent; it is not universally better. The mixed C=32 throughput gain is
about 11.2%, with reported TTFT P95 and TPOT P95 ratios of 0.8161 and 0.5640, but only
5/16 combinations passed the two-wave gate. The 509.06 vs 347.05 TP1 comparison is a
same-R7-protocol saturation observation, not a cross-protocol speedup.

## Not KV-cache-aware

The cost formula does not read KV occupancy, prefix locality, queue state, or vision-encoder
cost. A KV-aware router would need those signals. No such implementation is claimed.
