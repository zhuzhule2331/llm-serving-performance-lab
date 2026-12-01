# Data Parallel DP2

Two independent vLLM instances each hold a full replica. The client chooses the replica; KV
cache is not shared.

## Routing modes

- **RR:** `ports[i % 2]`, deterministic and simple.
- **COST:** per-request `cost = 1 + prompt_tokens / 512`; choose the replica with the
  smallest sum of in-flight request costs. The cost is released on completion.

`cost_router.py` is an independent CPU teaching implementation of that formula, not the
original server scheduler. It is tested and does not import vLLM.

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
