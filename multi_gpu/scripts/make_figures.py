#!/usr/bin/env python3
"""Generate repo figures from frozen aggregate tables.

The figures are descriptive. They do not combine incompatible protocols.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
COLORS = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
})


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def provenance(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color="#555555", ha="left", va="bottom")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, format="svg")
    plt.close(fig)
    print("wrote", FIG / name)


def fig_tp2():
    rows = read_csv(ROOT / "data/r6_tp2_text.csv")
    cs = ["C1", "C2", "C4", "C8", "C16"]
    labels = [
        ("TP2_BF16_G16", "TP2 BF16 G16", COLORS[0]),
        ("TP2_W8_NO_G16", "TP2 W8 (under-captured)", COLORS[1]),
        ("TP2_W8_G16", "TP2 W8 G16", COLORS[2]),
    ]
    by = {row["config"]: row for row in rows}
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = range(len(cs))
    width = 0.25
    for i, (key, label, color) in enumerate(labels):
        vals = [float(by[key][c]) for c in cs]
        ax.bar([v + (i - 1) * width for v in x], vals, width=width,
               label=label, color=color, edgecolor="white", linewidth=0.4)
    ax.set_xticks(list(x), cs)
    ax.set_ylabel("Output throughput (tok/s)")
    ax.set_xlabel("Client concurrency")
    ax.set_title("TP2 text throughput: same-G16 pure W8 ablation")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, 430)
    provenance(fig, "Source: data/r6_tp2_text.csv (A: R6 archive, 236/236 artifact hashes). "
                    "BF16 G16 vs W8 G16: 18/20 gate; C=8 230.1965→302.6170, C=16 322.9091→393.5454.")
    save(fig, "fig_tp2_w8_g16.svg")


def fig_dp():
    rows = read_csv(ROOT / "data/r7_saturation_matrix.csv")
    tasks = {
        "DP2_W8_RR_SAT_G32": ("DP2 W8 RR G32", COLORS[0]),
        "DP2_W8_COST_SAT_G32": ("DP2 W8 COST G32", COLORS[2]),
        "TP1_W8_SAT_G32": ("TP1 W8 G32", COLORS[3]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=False)
    for ax, workload in zip(axes, ("sat_text", "sat_mixed")):
        for key, (label, color) in tasks.items():
            pts = [(int(r["concurrency"]), float(r["output_tps"]))
                   for r in rows if r["task"] == key and r["workload"] == workload]
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    linewidth=2, markersize=4, label=label, color=color)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"])
        ax.set_xlabel("Global client concurrency")
        ax.set_ylabel("Output throughput (tok/s)")
        ax.set_title(workload.replace("_", " "))
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("R7 saturation matrix (frozen aggregate)", y=1.02, fontsize=12)
    provenance(fig, "Source: data/r7_saturation_matrix.csv (A: R7 matrix). Same R7 protocol within each panel. "
                    "DP and TP1 are different topologies; C=64 text DP RR 509.06 vs TP1 347.05 is descriptive.")
    save(fig, "fig_dp_saturation.svg")


def fig_memory():
    rows = read_csv(ROOT / "data/r6_memory_kv.csv")
    order = ["TP1_BF16", "TP1_W8_G16", "TP2_BF16_G16", "TP2_W8_G16", "PP2_G16"]
    by = {r["config"]: r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    x = range(len(order))
    mem = [float(by[k]["model_load_gib_per_rank"]) for k in order]
    kv = [float(by[k]["logical_kv_tokens"]) / 1000 for k in order]
    axes[0].bar(x, mem, color=COLORS[0], edgecolor="white")
    axes[0].set_xticks(list(x), [k.replace("_", "\n") for k in order], fontsize=7)
    axes[0].set_ylabel("Model loading (GiB / rank)")
    axes[0].set_title("Model-loading accounting")
    axes[1].bar(x, kv, color=COLORS[1], edgecolor="white")
    axes[1].set_xticks(list(x), [k.replace("_", "\n") for k in order], fontsize=7)
    axes[1].set_ylabel("Logical KV tokens (thousands)")
    axes[1].set_title("Logical KV capacity")
    fig.suptitle("TP2 W8 memory and KV accounting", y=1.02)
    provenance(fig, "Source: data/r6_memory_kv.csv (A: R6 server logs; TP1_BF16 remains H). "
                    "Model-loading values, not total process memory; KV is logical capacity, not concurrency. "
                    "DP2 is two independent replicas.")
    save(fig, "fig_memory_kv.svg")


def fig_comm():
    rows = read_csv(ROOT / "data/communication_mg02.csv")
    labels = [r["size"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    width = 0.27
    series = [
        ("custom_v1_p50_us", "Custom V1", COLORS[0]),
        ("custom_v3_p50_us", "Custom V3", COLORS[2]),
        ("nccl_p50_us", "NCCL same-program", COLORS[3]),
    ]
    for i, (key, label, color) in enumerate(series):
        vals = [float(r[key]) for r in rows]
        ax.bar([v + (i - 1) * width for v in x], vals, width=width,
               label=label, color=color, edgecolor="white", linewidth=0.4)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("P50 AllReduce latency (µs)")
    ax.set_xlabel("Message size (16-step dependent batch)")
    ax.set_title("MG02 communication microbenchmark")
    ax.legend(frameon=False)
    provenance(fig, "Source: data/communication_mg02.csv (H: MG02 record; source recovered, runtime hash unverified). "
                    "Custom V3 vs V1 is a microbenchmark result, not a model speedup. NCCL was faster at every point.")
    save(fig, "fig_communication.svg")


def fig_pp():
    rows = read_csv(ROOT / "data/pp_stage_text.csv")
    cs = ["C1", "C2", "C4", "C8", "C16"]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    x = range(len(cs))
    width = 0.26
    for i, row in enumerate(rows):
        vals = [float(row[c]) for c in cs]
        ax.bar([v + (i - 1) * width for v in x], vals, width=width,
               label=row["config"].replace("PP2_", "PP2 ").replace("_", "/"),
               color=COLORS[i], edgecolor="white", linewidth=0.4)
    ax.set_xticks(list(x), cs)
    ax.set_ylabel("Text output throughput (tok/s)")
    ax.set_xlabel("Client concurrency")
    ax.set_title("PP2 text throughput by layer partition")
    ax.legend(frameon=False, loc="upper left")
    provenance(fig, "Source: data/pp_stage_text.csv (16/20 and 20/16: A, R7 matrix; 18/18: A, R6 matrix). "
                    "Different batches; not a strict ABBA ranking. 16/20 and 20/16 gate: 0/20 each.")
    save(fig, "fig_pp_stage.svg")


def diagram_boxes():
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    boxes = [
        (0.2, 2.9, 2.2, 1.2, "BF16 activation\nX[M, 4096]", COLORS[0]),
        (3.0, 3.3, 2.5, 1.2, "Rank-local INT8 weight\nGate-Up [12288,4096]\nDown [4096,6144]", COLORS[1]),
        (3.0, 1.2, 2.5, 1.2, "Per-token INT8\nactivation + FP32 scale", COLORS[3]),
        (6.1, 2.9, 2.0, 1.2, "W8A8 / W8A16\nINT32 accum", COLORS[2]),
        (8.4, 2.9, 1.4, 1.2, "FP32 dequant\nBF16 out", COLORS[4]),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                    facecolor=color, edgecolor="white", alpha=0.9))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color="white", fontsize=8, weight="bold")
    arrows = [
        ((2.4, 3.5), (3.0, 3.9)),
        ((2.4, 3.5), (3.0, 1.8)),
        ((5.5, 3.9), (6.1, 3.5)),
        ((5.5, 1.8), (6.1, 3.5)),
        ((8.1, 3.5), (8.4, 3.5)),
    ]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=12,
                                     linewidth=1.3, color="#444444"))
    ax.text(0.2, 4.7, "TP2 W8 data flow (logical)", fontsize=13, weight="bold")
    ax.text(0.2, 0.35, "Outer row-parallel AllReduce restores the full Down output; "
                       "rank-local scales are not globally equivalent (see docs/tp_w8_quantization.md).",
            fontsize=8, color="#555555")
    save(fig, "fig_tp_dataflow.svg")


def diagram_pp():
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    rows = [
        ("16/20", 0.8, "Worker 0: layers 0–15", "Worker 1: layers 16–35", COLORS[0]),
        ("20/16", 2.0, "Worker 0: layers 0–19", "Worker 1: layers 20–35", COLORS[2]),
        ("18/18", 3.2, "Worker 0: layers 0–17", "Worker 1: layers 18–35", COLORS[3]),
    ]
    for label, y, a, b, color in rows:
        ax.text(0.15, y + 0.2, label, fontsize=9, weight="bold")
        ax.add_patch(FancyBboxPatch((1.3, y), 3.2, 0.55, boxstyle="round,pad=0.03",
                                    facecolor=color, edgecolor="white", alpha=0.9))
        ax.text(2.9, y + 0.28, a, color="white", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyBboxPatch((5.2, y), 3.2, 0.55, boxstyle="round,pad=0.03",
                                    facecolor=color, edgecolor="white", alpha=0.9))
        ax.text(6.8, y + 0.28, b, color="white", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyArrowPatch((4.5, y + 0.28), (5.2, y + 0.28),
                                     arrowstyle="->", mutation_scale=10, color="#444444"))
    ax.text(0.15, 3.75, "PP2 layer partition (worker PID attested)", fontsize=12, weight="bold")
    ax.text(0.15, 0.35, "R7 16/20 and 20/16: 0/20 performance-gate combinations each; "
                        "18/18 is the R6 baseline. No microbatch scheduler is implemented.",
            fontsize=8, color="#555555")
    save(fig, "fig_pp_partition.svg")


if __name__ == "__main__":
    fig_tp2()
    fig_dp()
    fig_memory()
    fig_comm()
    fig_pp()
    diagram_boxes()
    diagram_pp()
