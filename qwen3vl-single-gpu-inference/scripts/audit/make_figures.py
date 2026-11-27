#!/usr/bin/env python3
"""Regenerate the small set of public charts from aggregate result tables.

Run with a Python environment that has matplotlib installed:
    python scripts/audit/make_figures.py
The script reads only tracked CSV/JSON files; it does not import CUDA or torch.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = ROOT / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2b5d8a"
ORANGE = "#d07a2d"
GREEN = "#3b7d5b"
RED = "#a63d40"
GRID = "#d7dde5"
TEXT = "#263238"


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def annotate_bars(ax, bars, values, fmt="{:.1f}"):
    for bar, value in zip(bars, values):
        ax.annotate(
            fmt.format(value),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )


def throughput():
    data = rows(RESULTS / "serving/closed_loop.csv")
    selected = {
        (r["arm"], r["concurrency"]): float(r["output_tok_s"])
        for r in data
        if r["experiment"] == "09C2" and r["workload"] == "TEXT"
        and r["arm"] in {"B1", "B2"} and r["concurrency"] in {"1", "8"}
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    groups = ["C=1", "C=8"]
    b1 = [selected[("B1", "1")], selected[("B1", "8")]]
    b2 = [selected[("B2", "1")], selected[("B2", "8")]]
    x = np.arange(len(groups))
    width = 0.34
    bars1 = ax.bar(x - width / 2, b1, width, label="B1 BF16 graph", color=BLUE)
    bars2 = ax.bar(x + width / 2, b2, width, label="B2 dynamic W8 graph", color=ORANGE)
    annotate_bars(ax, bars1, b1)
    annotate_bars(ax, bars2, b2)
    ax.set_xticks(x, groups)
    ax.set_ylabel("TEXT output throughput (tok/s)")
    ax.set_title("09C2 fixed-concurrency text throughput")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.text(
        0.99, -0.25,
        "B2/B1: C=1 +58.3%, C=8 +50.3%; two reversed rounds; text workload",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=TEXT,
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "throughput_09c2.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def memory_kv():
    data = rows(RESULTS / "serving/runtime_memory.csv")
    wanted = [
        ("B1 R1", "B1", "1"),
        ("B2 R1", "B2", "1"),
        ("B2 R2", "B2", "2"),
    ]
    lookup = {
        (r["arm"], r["round"]): r
        for r in data if r["experiment"] == "09C2"
    }
    labels = [label for label, arm, rnd in wanted]
    mem = [float(lookup[(arm, rnd)]["model_load_gib"]) for _, arm, rnd in wanted]
    kv = [int(lookup[(arm, rnd)]["kv_tokens"]) for _, arm, rnd in wanted]

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    bars = axes[0].bar(labels, mem, color=[BLUE, ORANGE, ORANGE])
    annotate_bars(axes[0], bars, mem, "{:.2f}")
    axes[0].set_ylabel("model-loading memory (GiB)")
    axes[0].set_title("Model loading footprint")
    bars = axes[1].bar(labels, kv, color=[BLUE, ORANGE, ORANGE])
    annotate_bars(axes[1], bars, kv, "{:,.0f}")
    axes[1].set_ylabel("KV token capacity")
    axes[1].set_title("Startup KV capacity")
    for ax in axes:
        style(ax)
    fig.text(
        0.5, -0.04,
        "09C2, same 85% budget; KV capacity is not request concurrency.",
        ha="center", fontsize=7.5, color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "memory_kv_09c2.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def kernel():
    data = rows(RESULTS / "kernel/shape_dispatch.csv")
    paced = [r for r in data if r["mode"] == "PACED"]
    by_m = {}
    for row in paced:
        m = int(row["m"])
        current = by_m.get(m)
        if current is None or float(row["candidate_us"]) < float(current["candidate_us"]):
            by_m[m] = row
    m_values = sorted(by_m)
    bf16 = [float(by_m[m]["bf16_us"]) for m in m_values]
    candidate = [float(by_m[m]["candidate_us"]) for m in m_values]
    speedup = [float(by_m[m]["speedup"]) for m in m_values]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    axes[0].plot(m_values, bf16, marker="o", color=BLUE, label="BF16")
    axes[0].plot(m_values, candidate, marker="s", color=ORANGE, label="best candidate")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("M (token rows, log2 scale)")
    axes[0].set_ylabel("latency (µs)")
    axes[0].set_title("Single MLP, PACED")
    axes[0].legend(frameon=False, fontsize=8)
    bars = axes[1].bar([str(m) for m in m_values], speedup, color=GREEN)
    annotate_bars(axes[1], bars, speedup, "{:.2f}×")
    axes[1].set_xlabel("M")
    axes[1].set_ylabel("BF16 / candidate")
    axes[1].set_title("Best observed candidate")
    for ax in axes:
        style(ax)
    fig.text(
        0.5, -0.04,
        "Candidate peak, not the final dispatch policy; 3.51× at M=192 is A8_SL.",
        ha="center", fontsize=7.5, color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "kernel_dispatch.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def serving():
    data = rows(RESULTS / "serving/joint02.csv")
    configs = ["J0", "J4", "J7"]
    colors = [BLUE, GREEN, ORANGE]
    goodput, slo, rejected = [], [], []
    for cfg in configs:
        subset = [r for r in data if r["config"] == cfg]
        goodput.append(sum(float(r["window_goodput"]) for r in subset) / len(subset))
        slo.append(sum(int(r["slo_passed"]) for r in subset))
        rejected.append(sum(int(r["rejected"]) for r in subset))
    offered = sum(int(r["offered"]) for r in data if r["config"] == "J0")
    slo_pct = [100 * x / offered for x in slo]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5))
    bars = axes[0].bar(configs, goodput, color=colors)
    annotate_bars(axes[0], bars, goodput, "{:.2f}")
    axes[0].set_ylabel("window goodput (req/s)")
    axes[0].set_title("JOINT-02 operating points")
    bars = axes[1].bar(configs, slo_pct, color=colors)
    annotate_bars(axes[1], bars, slo_pct, "{:.1f}%")
    for idx, value in enumerate(rejected):
        axes[1].annotate(
            f"reject {value}",
            xy=(idx, slo_pct[idx]),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center", va="top", fontsize=7.5, color=TEXT,
        )
    axes[1].set_ylabel("offered SLO (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Offered SLO and active rejection")
    for ax in axes:
        style(ax)
    fig.text(
        0.5, -0.04,
        "Two 40 s windows, 2 offered req/s, 160 offered per point; J7 is not rejection-free.",
        ha="center", fontsize=7.5, color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "serving_joint02.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def lm_head():
    data = json.loads((RESULTS / "lm_head/final_bench_results.summary.json").read_text())
    stats = data["stats"]
    labels = ["BF16 torch.mm", "INT8 V2", "INT8 vec4"]
    values = [stats["bf16"]["median_ms"], stats["v2"]["median_ms"], stats["vec4"]["median_ms"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    bars = ax.bar(labels, values, color=[BLUE, ORANGE, GREEN])
    annotate_bars(ax, bars, values, "{:.3f} ms")
    ax.set_ylabel("median latency (ms)")
    ax.set_title("LM Head single-kernel probe")
    ax.text(
        0.5, 0.84,
        f"BF16 / vec4 = {data['bf16_div_vec4']:.3f}×\nV2 / vec4 = {data['v2_div_vec4']:.3f}×",
        transform=ax.transAxes, ha="center", fontsize=8, color=TEXT,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID),
    )
    style(ax)
    fig.text(
        0.5, -0.04,
        "Synthetic BF16-rounded activation; 12 rounds × 64; single kernel, not end-to-end.",
        ha="center", fontsize=7.5, color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "lm_head_probe.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    throughput()
    memory_kv()
    kernel()
    serving()
    lm_head()
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
