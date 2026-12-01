#!/usr/bin/env python3
"""Payload bandwidth model and component-based estimates, never pipeline measurements.

Reads curated comparison CSVs via budget_fit.load. The default inputs are in
results/audit_final/compare_<dataset>; there is no legacy fallback. An explicit
--comparison-dir selects a different diagnostic input. The payload model assumes
uniform IVF list lengths and streams code bytes at the separately measured read bandwidth.
It omits norms, IDs, metadata, list imbalance, shared-memory selection, coarse search,
launch costs and caching. It is a simplified streaming estimate, not a fitted predictor
or a strict lower bound: cache reuse or a faster effective gather rate can beat it.
CPU bandwidth is calibrated on an older SIFT synthetic-candidate rerank microbenchmark;
its transfer to real candidates or DEEP10M is an explicit modeling assumption.

The sum/max estimates use separately measured candidate and CPU-rerank stage totals.
They exclude overlap overhead and pipeline fill/drain; neither is an end-to-end measurement.
"""
import argparse
from math import isfinite
from pathlib import Path
from statistics import median

from budget_fit import FRACTIONS, RAW_MB, TARGETS, load, read_csv, write_csv

SHAPES = {"sift": (1_000_000, 128, 1024), "deep10m": (10_000_000, 96, 4096)}
PEAK_GBS = 696.0
DEFAULT_CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "docs" / "audit_calibration"


def calibrate(calibration_dir=DEFAULT_CALIBRATION_DIR):
    """Read versioned reference microbenchmarks, independent of results or cwd."""
    gpu = [float(r["gbs"]) for r in read_csv(Path(calibration_dir) / "bandwidth_a40.csv")
           if r["test"] == "device_read"]
    rerank = read_csv(Path(calibration_dir) / "rerank_cpu_prefetch_sift.csv")
    largest_c = max(int(r["C"]) for r in rerank)
    # A named, reproducible calibration, rather than silently selecting the best result.
    cpu = [float(r["gbs"]) for r in rerank
           if int(r["C"]) == largest_c and int(r["threads"]) == 16
           and int(r["prefetch"]) == 4]
    if not gpu or not cpu:
        raise ValueError("missing device_read or C=max/threads=16/prefetch=4 CPU calibration")
    if any(not isfinite(value) or value <= 0 for value in gpu + cpu):
        raise ValueError("calibration bandwidths must be finite and positive")
    return median(gpu), median(cpu), largest_c


def load_probe_traffic(paths):
    """Read optional CPU-reconstructed traffic proxies with their source provenance."""
    traffic = {}
    for path in paths or []:
        for row in read_csv(path):
            key = (row["dataset"], int(row["nprobe"]))
            if key in traffic:
                raise ValueError(f"duplicate probe-traffic diagnostic for {key}")
            traffic[key] = {**row, "source": str(path)}
    return traffic


def model_rows(rows, ds, gpu_gbs, cpu_gbs, probe_traffic=None):
    n, d, lists = SHAPES[ds]
    output = []
    for row in rows:
        if row["library"] != "ours":
            continue
        r = row["raw"]
        nq, c, bits = row["nq"], row["C"], int(r["bits"])
        # Decimal GB/s calibration; all derived milliseconds use bytes / (GB/s * 1e6).
        scan_bytes = nq * row["nprobe"] / lists * n * d * bits / 8
        rerank_bytes = nq * c * d * 4
        scan_model_ms = scan_bytes / (gpu_gbs * 1e6)
        rerank_model_ms = rerank_bytes / (cpu_gbs * 1e6)
        candidate_ms = float(r["scan_ms"])
        rerank_ms = float(r["cpu_rerank_ms"])
        kernel_ms = float(r["scan_kernel_ms"])
        if any(not isfinite(value) or value <= 0
               for value in (candidate_ms, rerank_ms, kernel_ms)):
            raise ValueError(f"{row['source']}: non-finite or non-positive stage time")
        nominal_code_gbs = scan_bytes / kernel_ms / 1e6
        result = dict(
            dataset=ds, batch=row["batch"], bits=bits, topc=r["topc"],
            nprobe=row["nprobe"], C=c, nq=nq, recall=row["recall"],
            gpu_peak_mib=row["gpu_mb"], candidate_qps_measured=row["qps"],
            candidate_ms_measured=candidate_ms, rerank_ms_measured_separately=rerank_ms,
            kernel_ms_measured=kernel_ms, scan_code_payload_bytes=round(scan_bytes),
            rerank_vector_payload_bytes=rerank_bytes,
            scan_payload_model_ms=scan_model_ms, rerank_payload_model_ms=rerank_model_ms,
            model_sequential_payload_qps=nq*1000/(scan_model_ms+rerank_model_ms),
            model_ideal_overlap_payload_qps=nq*1000/max(scan_model_ms, rerank_model_ms),
            component_sum_qps_estimate=nq*1000/(candidate_ms+rerank_ms),
            ideal_overlap_qps_estimate=nq*1000/max(candidate_ms, rerank_ms),
            ideal_overlap_speedup_bound=(candidate_ms+rerank_ms)/max(candidate_ms, rerank_ms),
            nominal_code_payload_gbs=nominal_code_gbs,
            nominal_code_payload_fraction_of_peak=nominal_code_gbs/PEAK_GBS,
            gpu_read_calibration_gbs=gpu_gbs, cpu_calibration_gbs=cpu_gbs,
            end_to_end_measured=False, source=row["source"], input_scope=row["input_scope"],
            cpu_probe_proxy_source="", cpu_probe_proxy_total_visited="",
            cpu_probe_proxy_to_uniform_ratio="", cpu_probe_proxy_code_bytes="",
            cpu_probe_proxy_stream_model_ms="", kernel_time_over_uniform_model=kernel_ms/scan_model_ms,
            kernel_time_over_cpu_probe_proxy_model="")
        if probe_traffic is not None:
            proxy = probe_traffic.get((ds, row["nprobe"]))
            if proxy is None:
                raise ValueError(f"missing CPU probe proxy for {ds}, nprobe={row['nprobe']}")
            if tuple(int(proxy[k]) for k in ("n", "d", "nlist", "nq")) != (n, d, lists, nq):
                raise ValueError(f"{proxy['source']}: CPU probe proxy and benchmark shapes differ")
            visited = int(proxy["total_visited_vectors"])
            if visited <= 0:
                raise ValueError(f"{proxy['source']}: invalid visited-vector count")
            proxy_bytes = visited*d*bits/8
            proxy_ms = proxy_bytes/(gpu_gbs*1e6)
            result.update(cpu_probe_proxy_source=proxy["source"],
                          cpu_probe_proxy_total_visited=visited,
                          cpu_probe_proxy_to_uniform_ratio=float(proxy["visited_to_uniform_ratio"]),
                          cpu_probe_proxy_code_bytes=proxy_bytes,
                          cpu_probe_proxy_stream_model_ms=proxy_ms,
                          kernel_time_over_cpu_probe_proxy_model=kernel_ms/proxy_ms)
        output.append(result)
    return output


def budget_choices(rows):
    output = []
    for ds in sorted({r["dataset"] for r in rows}):
        subset = [r for r in rows if r["dataset"] == ds]
        for num, den in FRACTIONS:
            budget = RAW_MB[ds]*num/den
            for target in TARGETS:
                candidates = [r for r in subset if r["gpu_peak_mib"] <= budget
                              and r["recall"] >= target]
                for metric in ("candidate_qps_measured", "component_sum_qps_estimate",
                               "ideal_overlap_qps_estimate", "model_ideal_overlap_payload_qps"):
                    entry = dict(dataset=ds, budget=f"{num}/{den}", budget_mib=budget,
                                 recall_target=target, metric=metric,
                                 status="no_feasible_tested_configuration", bits="", topc="",
                                 nprobe="", C="", qps="", recall="", source="",
                                 end_to_end_measured=False)
                    if candidates:
                        best = max(candidates, key=lambda r: r[metric])
                        entry.update(status="feasible", bits=best["bits"], topc=best["topc"],
                                     nprobe=best["nprobe"], C=best["C"], qps=best[metric],
                                     recall=best["recall"], source=best["source"])
                    output.append(entry)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION_DIR,
                        help="versioned bandwidth references; default: docs/audit_calibration beside repo")
    parser.add_argument("--dataset", choices=sorted(SHAPES), action="append")
    parser.add_argument("--batch", default="128")
    parser.add_argument("--comparison-dir", help="curated input; requires exactly one --dataset")
    parser.add_argument("--csv", default="")
    parser.add_argument("--budget-csv", default="")
    parser.add_argument("--probe-traffic", action="append", type=Path,
                        help="optional CPU reconstruction CSV; repeat for both datasets")
    args = parser.parse_args()
    datasets = args.dataset or list(SHAPES)
    if args.comparison_dir and len(datasets) != 1:
        parser.error("--comparison-dir requires exactly one --dataset")
    try:
        gpu, cpu, c = calibrate(args.calibration_dir)
        traffic = load_probe_traffic(args.probe_traffic) if args.probe_traffic else None
        output = []
        for ds in datasets:
            output.extend(model_rows(load(args.results, ds, args.batch, args.comparison_dir),
                                     ds, gpu, cpu, traffic))
        if not output:
            raise ValueError("no own-method rows in curated input")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"Calibrations: GPU read {gpu:.2f} GB/s; CPU {cpu:.2f} GB/s "
          f"(SIFT synthetic candidates, C={c}, threads=16, prefetch=4).")
    print("Payload model omits metadata, selection, imbalance and overhead. "
          "Sum/max results below are estimates from separate stage measurements.")
    for r in output:
        print(f"{r['dataset']:<8} {r['bits']}-bit {r['topc']:<6} nprobe={r['nprobe']:<3} "
              f"C={r['C']:<4} candidate={r['candidate_qps_measured']:.0f} "
              f"component_sum_estimate={r['component_sum_qps_estimate']:.0f} "
              f"ideal_overlap_estimate={r['ideal_overlap_qps_estimate']:.0f} "
              f"ideal_speedup_bound={r['ideal_overlap_speedup_bound']:.3f}")
    if args.csv:
        write_csv(args.csv, output)
        print(f"wrote {args.csv}")
    if args.budget_csv:
        write_csv(args.budget_csv, budget_choices(output))
        print(f"wrote {args.budget_csv}")


if __name__ == "__main__":
    main()
