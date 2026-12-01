"""Read-only summary of the historical MG02 communication microbenchmark."""

from __future__ import annotations

import csv
from pathlib import Path


def load_rows(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "size",
        "steps",
        "custom_v1_p50_us",
        "custom_v3_p50_us",
        "custom_nccl_pair_p50_us", "nccl_p50_us",
    }
    missing = required - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return rows


def summarize(path: str | Path) -> dict:
    rows = load_rows(path)
    out = []
    for row in rows:
        v1 = float(row["custom_v1_p50_us"])
        v3 = float(row["custom_v3_p50_us"])
        nccl = float(row["nccl_p50_us"])
        out.append({
            "size": row["size"],
            "steps": int(row["steps"]),
            "v1_v3_reduction_pct": 100 * (1 - v3 / v1),
            "v1_nccl_ratio": v1 / nccl,
            "v3_nccl_ratio": v3 / nccl,
            "custom_pair_vs_nccl_ratio": float(row["custom_nccl_pair_p50_us"]) / nccl,
        })
    return {
        "scope": "COMMUNICATION_MICROBENCHMARK_ONLY_NOT_END_TO_END_MODEL",
        "rows": out,
        "provenance": "H: MG02 project record; original server CSV not in final archive",
    }
