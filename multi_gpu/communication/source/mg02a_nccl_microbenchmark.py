import csv
import json
import math
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path

SIZES = [16, 256, 1024, 4096, 8192, 16384, 32768, 65536,
         131072, 262144, 1048576, 4194304, 16777216]
MODES = {"single_sync": 1, "batched_async": 16}
WARMUP, REPEAT = 5, 30


def p95(xs):
    return sorted(xs)[math.ceil(len(xs) * 0.95) - 1]


def summarize(out):
    groups = {}
    for rank in range(2):
        rows = json.loads((out / f"rank{rank}_raw.json").read_text())
        assert len(rows) == 1560
        for r in rows:
            assert r["rank"] == rank
            key = (r["dtype"], r["mode"], r["bytes"])
            groups.setdefault(key, {}).setdefault(r["sample"], []).append(r)
    expected = {(d, m, s) for d in ("bf16", "fp32") for m in MODES for s in SIZES}
    assert set(groups) == expected
    summary = []
    for (dtype, mode, size), samples in groups.items():
        assert set(samples) == set(range(REPEAT))
        ev, wall = [], []
        for rows in samples.values():
            assert len(rows) == 2 and {r["rank"] for r in rows} == {0, 1}
            assert all(r["steps"] == MODES[mode] for r in rows)
            assert all(math.isfinite(r[k]) and r[k] > 0
                       for r in rows for k in ("event_us", "wall_us"))
            ev.append(max(r["event_us"] for r in rows))
            wall.append(max(r["wall_us"] for r in rows))
        e, w = statistics.median(ev), statistics.median(wall)
        summary.append(dict(dtype=dtype, mode=mode, bytes=size, samples=REPEAT,
            event_p50_us=round(e, 3), event_p95_us=round(p95(ev), 3),
            wall_p50_us=round(w, 3), wall_p95_us=round(p95(wall), 3),
            event_alg_GBps=round(size/e/1000, 6), wall_alg_GBps=round(size/w/1000, 6)))
    tmp = out / "allreduce_summary.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tmp.replace(out / "allreduce_summary.csv")
    print(f"SUMMARY_PASS cases={len(summary)}", flush=True)


def main():
    import torch
    import torch.distributed as dist
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 2
    out = Path(os.environ["MG02A_OUT"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    print(f"WORKER_START rank={rank} device={device}", flush=True)
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    rows = []
    try:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            itemsize = torch.empty((), dtype=dtype).element_size()
            for mode, steps in MODES.items():
                for size in SIZES:
                    x = torch.empty(size // itemsize, device=device, dtype=dtype)
                    expected = 3 * 2 ** (steps - 1)
                    for i in range(-WARMUP, REPEAT):
                        x.fill_(rank + 1)
                        dist.barrier(device_ids=[local])
                        torch.cuda.synchronize(device)
                        t0 = time.perf_counter_ns()
                        start.record()
                        for _ in range(steps):
                            dist.all_reduce(x, async_op=True).wait()
                        end.record()
                        end.synchronize()
                        wall = (time.perf_counter_ns() - t0) / 1000 / steps
                        event = start.elapsed_time(end) * 1000 / steps
                        if not bool(torch.all(x == expected).item()):
                            raise RuntimeError(f"CORRECTNESS_FAIL {rank=} {name=} {mode=} {size=}")
                        if i >= 0:
                            rows.append(dict(rank=rank, dtype=name, mode=mode, bytes=size,
                                steps=steps, sample=i, event_us=event, wall_us=wall))
                    if rank == 0:
                        print(f"CASE_PASS {name} {mode} bytes={size}", flush=True)
                    del x
        assert len(rows) == 1560
        (out / f"rank{rank}_raw.json").write_text(json.dumps(rows, indent=2))
        dist.barrier(device_ids=[local])
        if rank == 0:
            summarize(out)
        dist.barrier(device_ids=[local])
        print(f"MG02A_PASS rank={rank} samples={len(rows)}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
