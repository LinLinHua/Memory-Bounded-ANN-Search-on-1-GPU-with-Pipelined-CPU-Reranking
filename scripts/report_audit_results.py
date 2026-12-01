#!/usr/bin/env python3
"""Create a report-ready summary of one curated audit grid without altering source CSVs.

Run from the project root so the source paths written into outputs remain portable:
python3 scripts/report_audit_results.py --run results/audit_final
"""
import argparse
from pathlib import Path

from bandwidth_model import calibrate, load_probe_traffic, model_rows
from budget_fit import FRACTIONS, RAW_MB, TARGETS, analyze, load, write_csv


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|"*len(headers)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def tag(row):
    return f"{row['config']}, np={row['nprobe']}, C={row['C']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="results/audit_final")
    parser.add_argument("--batch", default="128")
    parser.add_argument("--probe-traffic", action="append", type=Path)
    args = parser.parse_args()
    run = Path(args.run)
    datasets = ("sift", "deep10m")
    data = {ds: load("results", ds, args.batch, run/f"compare_{ds}") for ds in datasets}
    gpu, cpu, _ = calibrate()
    lines = ["# Audited candidate-search and budget results", "",
             f"Input: `{run}`. One batch size: {args.batch}. All QPS measures candidate search "
             "from host queries to host candidates; exact CPU reranking is outside that timer.", "",
             "Memory is the sampled peak in MiB after the documented common runtime baseline. "
             "Budget feasibility is a post-hoc filter on that peak, not an enforced-B rerun. "
             "A common Recall@10 target is a lower bound; actual recalls are listed.", ""]
    fixed = []
    for ds, rows in data.items():
        for bits, c, baseline in [(8, 100, "gpu_ivf_sq8"), (4, 100, "gpu_ivf_sq4"),
                                  (1, 1000, "ivf_rabitq_b1")]:
            own = [r for r in rows if r["library"] == "ours" and int(r["raw"]["bits"]) == bits
                   and r["nprobe"] == 64 and r["C"] == c]
            ref = [r for r in rows if r["config"] == baseline and r["nprobe"] == 64 and r["C"] == c]
            if not own or not ref:
                continue
            for ours in own:
                base = max(ref, key=lambda r: r["qps"])
                fixed.append(dict(dataset=ds, bits=bits, topc=ours["raw"]["topc"], nprobe=64, C=c,
                                  ours_qps=ours["qps"], ours_recall=ours["recall"],
                                  ours_peak_mib=ours["gpu_mb"], baseline=baseline,
                                  baseline_qps=base["qps"], baseline_recall=base["recall"],
                                  baseline_peak_mib=base["gpu_mb"],
                                  candidate_speed_ratio=ours["qps"]/base["qps"],
                                  ours_source=ours["source"], baseline_source=base["source"]))
    lines += ["## Fixed-parameter comparison (nprobe 64)", "",
              "These ratios reproduce the table-3 style comparison, with actual recall "
              "displayed. They are not claims of exactly identical recall or global ANN optimality.", ""]
    lines += [markdown_table(["Dataset", "Ours", "C", "Ours QPS / R@10 / MiB", "Baseline",
                              "Baseline QPS / R@10 / MiB", "QPS ratio"],
                             [[r["dataset"], f"{r['bits']}-bit {r['topc']}", r["C"],
                               f"{r['ours_qps']:,.0f} / {r['ours_recall']:.5f} / {r['ours_peak_mib']:.1f}",
                               r["baseline"],
                               f"{r['baseline_qps']:,.0f} / {r['baseline_recall']:.5f} / {r['baseline_peak_mib']:.1f}",
                               f"{r['candidate_speed_ratio']:.3f}x"] for r in fixed]), ""]
    if fixed:
        write_csv(run/"fixed_parameter_comparison.csv", fixed)
    global_rows = []
    for ds, rows in data.items():
        budgets = analyze(rows, ds)
        write_csv(run/f"budget_{ds}.csv", budgets)
        lines += [f"## {ds}: best tested configuration under each budget", "",
                  f"Tested nprobe: {sorted({r['nprobe'] for r in rows})}; "
                  f"candidate counts: {sorted({r['C'] for r in rows})}. "
                  "SQ, PQ, RaBitQ and own methods are included only when present in the curated input.", ""]
        for target in TARGETS:
            table = []
            for a, b in FRACTIONS:
                ratio = f"{a}/{b}"
                eligible = [r for r in budgets if r["budget"] == ratio
                            and r["recall_target"] == target and r["status"] == "feasible"]
                result = dict(dataset=ds, budget=ratio, budget_mib=RAW_MB[ds]*a/b,
                              recall_target=target, status="no_feasible_tested_configuration",
                              library="", config="", nprobe="", C="", qps="", recall="",
                              gpu_peak_mib="", source="")
                if eligible:
                    best = max(eligible, key=lambda r: r["qps"])
                    result.update({k:best[k] for k in result if k in best})
                    table.append([ratio, f"{result['budget_mib']:.1f}", result["library"],
                                  tag(best), f"{best['qps']:,.0f}", f"{best['recall']:.5f}",
                                  f"{best['gpu_peak_mib']:.1f}"])
                else:
                    table.append([ratio, f"{result['budget_mib']:.1f}", "No tested fit", "—", "—", "—", "—"])
                global_rows.append(result)
            lines += [f"Recall@10 >= {target:.2f}", "", markdown_table(
                ["Budget / raw", "B (MiB)", "Winner", "Configuration", "Candidate QPS", "R@10", "Peak MiB"], table), ""]
    write_csv(run/"global_budget_winners.csv", global_rows)
    traffic = load_probe_traffic(args.probe_traffic) if args.probe_traffic else None
    models = [m for ds, rows in data.items() for m in model_rows(rows, ds, gpu, cpu, traffic)]
    write_csv(run/"bandwidth_model.csv", models)
    lines += ["## Stage tradeoffs: measured components, estimated full-search behavior", "",
              "The following rows use nprobe 64 and show the main fused configurations. "
              "Stage-sum and ideal-overlap QPS are arithmetic estimates from separately measured "
              "stage totals; neither is a pipeline measurement.", ""]
    chosen = [r for r in models if r["nprobe"] == 64 and r["topc"] == "fused"
              and ((r["bits"] in (4,8) and r["C"] == 100) or (r["bits"] == 1 and r["C"] == 1000))]
    lines += [markdown_table(["Dataset", "Bits / C", "Candidate ms", "CPU rerank ms",
                              "Candidate QPS", "Stage-sum estimate QPS", "Ideal-overlap estimate QPS", "Ideal speedup bound"],
                             [[r["dataset"], f"{r['bits']} / {r['C']}",
                               f"{r['candidate_ms_measured']:.3f}", f"{r['rerank_ms_measured_separately']:.3f}",
                               f"{r['candidate_qps_measured']:,.0f}", f"{r['component_sum_qps_estimate']:,.0f}",
                               f"{r['ideal_overlap_qps_estimate']:,.0f}", f"{r['ideal_overlap_speedup_bound']:.3f}x"]
                              for r in chosen]), "",
              "## Bandwidth-model scope", "",
              f"Reference streaming rates: GPU {gpu:.2f} GB/s; CPU {cpu:.2f} GB/s. "
              "Versioned inputs and hashes are in docs/audit_calibration/README.md. The GPU model "
              "assumes uniform list lengths and counts code bytes only. The CPU calibration is from "
              "a SIFT synthetic-candidate microbenchmark and may not transfer to real candidates "
              "or DEEP10M. Metadata, selection, cache reuse, imbalance and launch/copy overhead "
              "are omitted. This is a simplified streaming model, not a strict time bound.", "",
              "The absence of a tested fit does not prove global infeasibility. No conclusion "
              "about measured pipeline throughput, single-query P50/P99 latency or full CPU "
              "thread scaling follows from these candidate-search results.", ""]
    if traffic:
        lines += ["## CPU-reconstructed probed-list traffic diagnostic", "",
                  "This optional diagnostic reconstructs nearest centroids in float64 on the CPU. "
                  "It is a visited-vector proxy, not measured GPU DRAM traffic; GPU FP32 rounding "
                  "or boundary tie breaking may differ. The uniform model remains unchanged; "
                  "the added proxy fields isolate the effect of nonuniform probed-list sizes.", "",
                  markdown_table(["Dataset", "nprobe", "Proxy visits / uniform", "Exact boundary ties",
                                  "Small-boundary-gap queries", "Source"],
                                 [[key[0], key[1], f"{float(r['visited_to_uniform_ratio']):.5f}",
                                   r["exact_boundary_tie_queries"], r["small_boundary_gap_queries"],
                                   f"`{r['source']}`"] for key, r in sorted(traffic.items())]), "",
                  "List imbalance can raise the bytes scanned, but this diagnostic alone cannot "
                  "explain metadata reads, fused selection, memory transaction efficiency, cache "
                  "reuse or launch overhead. The proxy-adjusted model errors are preserved in "
                  "bandwidth_model.csv rather than being presented as a fitted predictor.", ""]
    (run/"analysis_summary.md").write_text("\n".join(lines))
    print(f"wrote {run/'analysis_summary.md'} and supporting CSVs")


if __name__ == "__main__":
    main()
