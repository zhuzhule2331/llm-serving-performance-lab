"""Regenerate the README figure from audited historical CSV tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
repo = here.parents[1]
with (repo / "results/serving/closed_loop.csv").open(newline="") as stream:
    throughput = {(r["arm"], int(r["concurrency"])): float(r["output_tok_s"])
                  for r in csv.DictReader(stream) if r["experiment"] == "09C2" and r["workload"] == "TEXT"}
with (repo / "results/kernel/shape_dispatch.csv").open(newline="") as stream:
    micro = next(r for r in csv.DictReader(stream)
                 if r["m"] == "192" and r["mode"] == "PACED" and r["candidate"] == "A8_SL")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"wspace": 0.42})
fig.patch.set_facecolor("#f4f6fa")
for ax in axes:
    ax.set_facecolor("white")
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.grid(axis="y", color="#e7ebf3", zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=9)
colors = ["#7a879b", "#106c79", "#a75f23"]

for ax, c in zip(axes[:2], (1, 8)):
    vals = [throughput[arm, c] for arm in ("B1", "B2", "B4")]
    bars = ax.bar(["B1 BF16", "B2 Dynamic", "B4 Hybrid"], vals, color=colors, zorder=3)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_ylim(0, max(vals)*1.23)
    ax.set_title(f"09C2 text, C={c}", loc="left", fontweight="bold")
    ax.set_ylabel("Output tokens / s")

ax = axes[2]
vals = [float(micro[k]) for k in ("bf16_us", "candidate_us")]
bars = ax.bar(["BF16", "A8_SL"], vals, color=[colors[0], "#694a88"], zorder=3)
ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
ax.set_ylim(0,max(vals)*1.23)
ax.set_title("Single MLP, paced M=192", loc="left", fontweight="bold")
ax.set_ylabel("Median latency (µs)")
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.80)
fig.text(0.07, 0.91, "Historical RTX 3090 measurements", fontsize=15, fontweight="bold")
fig.text(0.07, 0.055, "09C2 uses fixed-concurrency service requests. The single-MLP test uses a separate kernel protocol.",
         fontsize=9, color="#40506a")
fig.savefig(here / "historical_performance.png", dpi=160)
