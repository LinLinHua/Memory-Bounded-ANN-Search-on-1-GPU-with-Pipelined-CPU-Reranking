#!/usr/bin/env python3
"""Plot curated measured candidate-search results separately from stage-based estimates.

Needs Matplotlib; analysis itself only uses the standard library. The plot data is saved
beside the figures with actual recalls and source paths for traceability. No old sweep
files are loaded. A missing fit is a gap, never a zero-throughput measurement.
The default inputs are results/audit_final/compare_<dataset>. Older comparisons
require explicit --sift-dir/--deep10m-dir overrides and receive a legacy warning.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from budget_fit import FRACTIONS, LIBRARIES, RAW_MB, analyze, load, write_csv
from bandwidth_model import DEFAULT_CALIBRATION_DIR, budget_choices, calibrate, model_rows


COLORS = {"ours": "#156b9a", "faiss": "#c77c2a", "cuvs": "#43865d"}
NAMES = {"ours": "Ours", "faiss": "Faiss", "cuvs": "cuVS"}
DSNAMES = {"sift": "SIFT1M", "deep10m": "DEEP10M"}


def family(row):
    if row["library"] == "ours":
        return f"Ours {row['config']}"
    name = row["config"].replace("gpu_", "").replace("ivf_", "IVF-")
    return NAMES[row["library"]] + " " + name


def pareto(rows):
    # A point is useful if no higher-recall point is at least as fast.
    kept, fastest = [], -math.inf
    for row in sorted(rows, key=lambda r: (-r["recall"], -r["qps"])):
        if row["qps"] > fastest:
            kept.append(row)
            fastest = row["qps"]
    return list(reversed(kept))


def save(fig, directory, name):
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=180, bbox_inches="tight")


def render(results, directories, output, batch, calibration_dir=DEFAULT_CALIBRATION_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    loaded = {ds: load(results, ds, batch, directory) for ds, directory in directories.items()}
    source_paths = sorted({Path(r["source"]) for rows in loaded.values() for r in rows})
    source_paths += [Path(calibration_dir) / name for name in
                     ("bandwidth_a40.csv", "rerank_cpu_prefetch_sift.csv")]
    source_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    budgets = {ds: analyze(rows, ds) for ds, rows in loaded.items()}
    for ds, rows in budgets.items():
        write_csv(output / f"budget_{ds}.csv", rows)
    plot_rows = []
    for ds, rows in loaded.items():
        for r in rows:
            plot_rows.append({k: v for k, v in {"dataset": ds, **r}.items() if k != "raw"})
    write_csv(output / "recall_qps_points.csv", plot_rows)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, len(loaded), figsize=(14, 6.5), squeeze=False)
    all_families = sorted({family(r) for rows in loaded.values() for r in rows})
    cmap = plt.get_cmap("tab20")
    styles = {label: cmap(i % 20) for i, label in enumerate(all_families)}
    legend = {}
    for ax, (ds, rows) in zip(axes[0], loaded.items()):
        for label in all_families:
            group = [r for r in rows if family(r) == label]
            if not group:
                continue
            useful = pareto(group)
            ax.scatter([r["recall"] for r in group], [r["qps"]/1000 for r in group],
                       color=styles[label], s=12, alpha=.22)
            line, = ax.plot([r["recall"] for r in useful], [r["qps"]/1000 for r in useful],
                            marker="o", markersize=4, linewidth=1.5,
                            color=styles[label], label=label)
            legend[label] = line
        ax.axvline(.95, color=".55", linestyle="--", linewidth=.8)
        ax.axvline(.99, color=".75", linestyle=":", linewidth=.8)
        ax.set(title=DSNAMES[ds], xlabel="Recall@10 after exact CPU rerank",
               ylabel="Measured candidate-search throughput (thousand QPS)")
        ax.set_xlim(max(0, min(r["recall"] for r in rows)-.015), 1.002)
        ax.grid(alpha=.2)
    fig.suptitle(f"Recall and candidate throughput | batch {batch}\n"
                 "Host queries to host candidates; exact rerank excluded; lines show per-family Pareto points",
                 y=.99)
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=4, fontsize=8,
               bbox_to_anchor=(.5, -.03))
    fig.tight_layout(rect=(0, .17, 1, .90))
    save(fig, output, "recall_qps")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(loaded), figsize=(13, 4.5), squeeze=False)
    for ax, (ds, _) in zip(axes[0], loaded.items()):
        rows = budgets[ds]
        for library in LIBRARIES:
            selected = [next(r for r in rows if r["budget"] == f"{a}/{b}"
                             and r["recall_target"] == .95 and r["library"] == library)
                        for a, b in FRACTIONS]
            values = [r["qps"]/1000 if r["status"] == "feasible" else math.nan for r in selected]
            ax.plot(range(4), values, marker="o", label=NAMES[library], color=COLORS[library])
        ax.set_xticks(range(4), [f"{a}/{b}\n{RAW_MB[ds]*a/b:.1f}" for a, b in FRACTIONS])
        ax.set(title=DSNAMES[ds], xlabel="Budget / raw FP32 size\nBudget in MiB",
               ylabel="Candidate throughput\n(thousand QPS)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .82),
               ncol=3, frameon=False)
    fig.suptitle(f"GPU budget comparison at Recall@10 >= 0.95 | batch {batch}\n"
                 "Post-hoc sampled-peak filter; gaps mean no tested fit; excludes rerank")
    fig.tight_layout(rect=(0, 0, 1, .76))
    save(fig, output, "budget_qps")
    plt.close(fig)

    gpu, cpu, _ = calibrate(calibration_dir)
    model = [r for ds, rows in loaded.items() for r in model_rows(rows, ds, gpu, cpu)]
    write_csv(output / "bandwidth_model.csv", model)
    choices = budget_choices(model)
    write_csv(output / "model_budget_choices.csv", choices)
    fig, axes = plt.subplots(1, len(loaded), figsize=(13, 4.9), squeeze=False)
    metrics = [("candidate_qps_measured", "Candidate stage measured", "-", "#156b9a"),
               ("component_sum_qps_estimate", "Stage-sum estimate", "--", "#c77c2a"),
               ("ideal_overlap_qps_estimate", "Ideal-overlap estimate", ":", "#43865d")]
    for ax, ds in zip(axes[0], loaded):
        for metric, label, style, color in metrics:
            values = []
            for a, b in FRACTIONS:
                row = next(r for r in choices if r["dataset"] == ds and r["budget"] == f"{a}/{b}"
                           and r["recall_target"] == .95 and r["metric"] == metric)
                values.append(row["qps"]/1000 if row["status"] == "feasible" else math.nan)
            ax.plot(range(4), values, marker="o", linestyle=style, label=label, color=color)
        ax.set_xticks(range(4), [f"{a}/{b}\n{RAW_MB[ds]*a/b:.1f}" for a, b in FRACTIONS])
        ax.set(title=DSNAMES[ds], xlabel="Budget / raw FP32 size\nBudget in MiB",
               ylabel="Own-method throughput\n(thousand QPS)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .80),
               ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Candidate measurements and full-search estimates | Recall@10 >= 0.95, batch {batch}\n"
                 "Each curve independently selects its best tested own-method configuration at each budget\n"
                 "Dashed/dotted rates use separate stages; pipeline throughput remains unmeasured")
    fig.tight_layout(rect=(0, 0, 1, .78))
    save(fig, output, "stage_estimates")
    plt.close(fig)
    if any(hashlib.sha256(path.read_bytes()).hexdigest() != digest
           for path, digest in source_hashes.items()):
        raise RuntimeError("a plotted source changed during figure generation")
    manifest = dict(
        matplotlib_version=matplotlib.__version__, batch=batch,
        plot_script="scripts/plot_audit_analysis.py",
        plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        stage_curve_selection="Each curve independently selects the best tested own-method configuration "
                              "at each budget/recall target; sum/max rates are estimates, not pipeline measurements",
        sources=[dict(path=str(path), sha256=digest, bytes=path.stat().st_size)
                 for path, digest in source_hashes.items()],
        outputs=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      bytes=path.stat().st_size)
                 for path in sorted(output.iterdir()) if path.suffix in (".png", ".pdf", ".csv")])
    (output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR,
                        help="versioned bandwidth references; default: docs/audit_calibration beside repo")
    parser.add_argument("--sift-dir")
    parser.add_argument("--deep10m-dir")
    parser.add_argument("--batch", default="128")
    parser.add_argument("--output", default="results/audit_final/figures")
    args = parser.parse_args()
    directories = {"sift": args.sift_dir, "deep10m": args.deep10m_dir}
    render(args.results, directories, Path(args.output), args.batch, args.calibration_dir)
    print(f"Saved measured plots, estimate plots and source CSVs to {args.output}")


if __name__ == "__main__":
    main()
