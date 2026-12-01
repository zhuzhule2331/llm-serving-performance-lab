"""CPU-only aggregation for the frozen R7 saturation matrix."""

from __future__ import annotations

import csv
from pathlib import Path

REQUIRED = {
    "task", "weight_mode", "protocol", "workload", "concurrency",
    "requests", "output_tps", "ttft_p95", "tpot_p95", "prompt_tokens",
}


def load_matrix(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty matrix")
    missing = REQUIRED - set(rows[0])
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return rows


def select(rows: list[dict], task: str | None = None, workload: str | None = None) -> list[dict]:
    out = rows
    if task is not None:
        out = [row for row in out if row["task"] == task]
    if workload is not None:
        out = [row for row in out if row["workload"] == workload]
    return out


def best_throughput(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        key = (row["protocol"], row["workload"], row["concurrency"])
        if key not in grouped or float(row["output_tps"]) > float(grouped[key]["output_tps"]):
            grouped[key] = row
    return sorted(grouped.values(), key=lambda r: (r["workload"], int(r["concurrency"]), r["task"]))


def summarize(rows: list[dict]) -> dict:
    tasks = sorted({row["task"] for row in rows})
    return {
        "scope": "FROZEN_R7_AGGREGATE_ONLY",
        "tasks": tasks,
        "rows": len(rows),
        "requests": sum(int(row["requests"]) for row in rows),
        "best": [
            {
                "task": row["task"],
                "workload": row["workload"],
                "concurrency": int(row["concurrency"]),
                "output_tps": float(row["output_tps"]),
            }
            for row in best_throughput(rows)
        ],
    }
