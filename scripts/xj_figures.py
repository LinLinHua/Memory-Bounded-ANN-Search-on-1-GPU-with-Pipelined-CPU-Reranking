#!/usr/bin/env python3
"""Figures for the XJ part of the report, from the CSVs in results/.

  docs/figures/xj_rerank_cpu_gpu.png   CPU vs GPU rerank time against C (DEEP10M, 1-bit candidates)
  docs/figures/xj_budget_qps.png       best pipelined QPS that fits each GPU budget (DEEP10M)

Usage: python3 scripts/xj_figures.py [--results results] [--out docs/figures]
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette, slots 1-3 (validated; aqua is under 3:1, so every line is labelled).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def last_rows(path, key):
    with open(path) as f:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(f)}


def rerank_figure(res, out):
    rows = last_rows(os.path.join(res, "xj_rerank_breakdown.csv"), ("label", "bits", "C"))
    pts = sorted((int(C), float(r["cpu_path_ms"]), float(r["gpu_path_ms"]))
                 for (lab, bits, C), r in rows.items() if lab == "deep10m" and bits == "1")
    Cs = [p[0] for p in pts]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot(Cs, [p[1] for p in pts], color=BLUE, lw=2, marker="o", ms=4, label="CPU (gather from DRAM)")
    ax.plot(Cs, [p[2] for p in pts], color=ORANGE, lw=2, marker="s", ms=4, label="GPU (zero-copy over PCIe)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Cs)
    ax.set_xticklabels([f"{c:,}" for c in Cs])
    ax.minorticks_off()
    ax.set_xlabel("Candidates per query (C)")
    ax.set_ylabel("Rerank time, 10,000 queries (ms)")
    ticks = [2, 5, 10, 20, 50, 100, 200]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(os.path.join(out, "xj_rerank_cpu_gpu.png"))
    plt.close(fig)


def budget_figure(res, out):
    rows = list(csv.DictReader(open(os.path.join(res, "xj_pipeline_budget.csv"))))
    fracs = [16, 8, 4, 2]
    best = {}  # (bits, den) -> (qps, batch, peak)
    for r in rows:
        lab = r["label"]
        if not lab.startswith("deep10m@1/") or r["mode"] != "pipelined":
            continue
        den = int(lab.split("/")[1])
        # docs/measurement.md: a setting fits only if the measured peak is within the budget too.
        if float(r["gpu_peak_mb"]) > float(r["budget_mb"]):
            continue
        k = (int(r["bits"]), den)
        if k not in best or float(r["qps"]) > best[k][0]:
            best[k] = (float(r["qps"]), int(r["batch"]), float(r["gpu_peak_mb"]))
    budget_mib = {den: next(int(float(r["budget_mb"])) for r in rows if r["label"] == f"deep10m@1/{den}")
                  for den in fracs}

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    xs = list(range(len(fracs)))
    styles = {1: (BLUE, "o", "1-bit, C=1000"), 4: (ORANGE, "s", "4-bit, C=100"), 8: (AQUA, "^", "8-bit, C=100")}
    for bits, (color, marker, name) in styles.items():
        px = [i for i, den in enumerate(fracs) if (bits, den) in best]
        py = [best[(bits, fracs[i])][0] / 1e3 for i in px]
        ax.plot(px, py, color=color, lw=2, marker=marker, ms=5, label=name)
    q, b, peak = best[(1, 8)]
    ax.annotate(f"only 1-bit fits\n{q/1e3:.1f}k QPS", (1, q / 1e3), xytext=(6, -26), textcoords="offset points",
                color=INK, fontsize=8)
    ax.text(0, 4, "nothing\nfits", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"1/{den}\n{budget_mib[den]:,} MiB" for den in fracs])
    ax.set_xlim(-0.4, len(fracs) - 0.6)
    ax.set_ylim(0, 55)
    ax.set_xlabel("GPU memory budget (share of FP32 data)")
    ax.set_ylabel("Pipelined QPS (thousands)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(os.path.join(out, "xj_budget_qps.png"))
    plt.close(fig)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rerank_figure(a.results, a.out)
    for k, v in sorted(budget_figure(a.results, a.out).items()):
        print(k, v)


if __name__ == "__main__":
    main()
