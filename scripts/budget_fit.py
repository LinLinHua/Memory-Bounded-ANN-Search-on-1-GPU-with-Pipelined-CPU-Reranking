#!/usr/bin/env python3
"""Rank curated candidate-search configurations under sampled GPU memory budgets.

Only results/audit_final/compare_<dataset>/*.csv is read by default. Older comparison
directories, root-level fix_*, sweep_ours_* and baseline CSVs are never used as an
automatic fallback. Memory is gpu_peak_mb in MiB; QPS excludes CPU reranking. A common recall target
is a lower bound, not identical measured recall. Missing tested configurations do not
prove global infeasibility or a crossover. Requires only the Python standard library.

python scripts/budget_fit.py --dataset deep10m --batch 128 --csv results/audit_budget_deep10m.csv
Use --comparison-dir for a new curated directory measured under docs/measurement.md.
"""
import argparse
import csv
import math
from pathlib import Path
import warnings

RAW_MB = {"sift": 1_000_000 * 128 * 4 / 2**20,
          "deep10m": 10_000_000 * 96 * 4 / 2**20}
FRACTIONS = [(1, 16), (1, 8), (1, 4), (1, 2)]
TARGETS = [0.90, 0.95, 0.99]
LIBRARIES = ["ours", "faiss", "cuvs"]
METRIC = "candidate_search_host_to_host_excludes_rerank"


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key, path, positive=False):
    try:
        value = float(row[key])
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"{path}: missing/invalid {key}") from error
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{path}: invalid {key}={value}")
    return value


def load(results, ds, batch=128, comparison_dir=None):
    """Fail closed on missing memory, quality or timing rather than inventing zero."""
    directory = Path(comparison_dir) if comparison_dir else Path(results) / "audit_final" / f"compare_{ds}"
    input_scope = "audited_final_default" if comparison_dir is None else "explicit_comparison_directory"
    if comparison_dir is not None and directory.resolve() == (Path(results) / f"compare_{ds}").resolve():
        input_scope = "explicit_legacy_comparison_directory"
        warnings.warn(f"explicitly reading legacy comparison directory: {directory}; "
                      "these results are not the audited final grid", stacklevel=2)
    if not directory.is_dir():
        raise ValueError(f"no curated comparison directory: {directory}")
    rows = []
    for path in sorted(directory.glob("*.csv")):
        if path.stat().st_size == 0:
            raise ValueError(f"empty comparison CSV: {path}")
        if path.name.startswith("ours"):
            library = "ours"
        elif path.name.startswith("faiss"):
            library = "faiss"
        elif path.name.startswith(("cuvs", "rabitq")):
            library = "cuvs"
        else:
            continue
        for raw in read_csv(path):
            nq = int(number(raw, "nq", path, True))
            raw_batch = int(number(raw, "batch", path))
            normalized_batch = nq if raw_batch == 0 else raw_batch
            wanted_batch = nq if str(batch) in ("all", "0") else int(batch)
            if normalized_batch != wanted_batch:
                continue
            if int(raw.get("rerank_timed", "0")) != 0:
                raise ValueError(f"{path}: CPU rerank is inside timed region")
            if "transfer" in raw and int(raw["transfer"]) != 1:
                raise ValueError(f"{path}: device-only timing is not comparable")
            gpu_mb = number(raw, "gpu_peak_mb", path, True)
            qps = number(raw, "qps", path, True)
            recall = number(raw, "recall10_rerank", path)
            if not 0 <= recall <= 1:
                raise ValueError(f"{path}: recall outside [0,1]")
            elapsed = number(raw, "scan_ms" if library == "ours" else "search_ms", path, True)
            if abs(qps / (nq * 1000 / elapsed) - 1) > 0.005:
                raise ValueError(f"{path}: QPS disagrees with elapsed candidate-search time")
            config = (f"{int(raw['bits'])}-bit {raw['topc']}" if library == "ours" else raw["algo"])
            rows.append(dict(library=library, config=config,
                             nprobe=int(number(raw, "nprobe", path, True)),
                             C=int(number(raw, "C", path, True)), nq=nq,
                             batch=normalized_batch, qps=qps, recall=recall, gpu_mb=gpu_mb,
                             source=str(path), input_scope=input_scope, raw=raw))
    if not rows:
        raise ValueError(f"{directory}: no comparable rows for batch={batch}")
    return rows


def analyze(rows, ds, targets=TARGETS):
    output = []
    scope = ",".join(map(str, sorted({row["nprobe"] for row in rows})))
    for num, den in FRACTIONS:
        budget = RAW_MB[ds] * num / den
        for target in targets:
            for library in LIBRARIES:
                candidates = [r for r in rows if r["library"] == library
                              and r["gpu_mb"] <= budget and r["recall"] >= target]
                row = dict(dataset=ds, batch=rows[0]["batch"], budget=f"{num}/{den}",
                           budget_mib=round(budget, 6), recall_target=target, library=library,
                           status="no_feasible_tested_configuration", config="", nprobe="",
                           C="", qps="", recall="", gpu_peak_mib="", source="",
                           metric=METRIC, tested_nprobe=scope,
                           budget_check="posthoc_sampled_peak_filter",
                           input_scope=",".join(sorted({r["input_scope"] for r in rows})))
                if candidates:
                    best = max(candidates, key=lambda r: (r["qps"], -r["gpu_mb"]))
                    row.update(status="feasible", config=best["config"], nprobe=best["nprobe"],
                               C=best["C"], qps=best["qps"], recall=best["recall"],
                               gpu_peak_mib=best["gpu_mb"], source=best["source"])
                output.append(row)
    return output


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(RAW_MB), required=True)
    parser.add_argument("--results", default="results",
                        help="base results directory; default input is audit_final/compare_<dataset> below it")
    parser.add_argument("--comparison-dir",
                        help="explicit override, including deliberately selected historical diagnostics")
    parser.add_argument("--batch", default="128", help="128, another fixed size, or all")
    parser.add_argument("--csv", default="")
    args = parser.parse_args()
    try:
        rows = load(args.results, args.dataset, args.batch, args.comparison_dir)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output = analyze(rows, args.dataset)
    print(f"{args.dataset}: {len(rows)} curated configurations, batch={rows[0]['batch']}; "
          f"nprobe={sorted({r['nprobe'] for r in rows})}")
    print(f"Input scope: {rows[0]['input_scope']}; directory: {Path(rows[0]['source']).parent}")
    print("QPS excludes exact rerank; memory uses sampled gpu_peak_mb in MiB.")
    print("Only tested configurations are ranked; no global crossover is inferred.")
    for r in output:
        prefix = f"B={r['budget']:<4} R>={r['recall_target']:.2f} {r['library']:<5}"
        if r["status"] == "feasible":
            print(f"{prefix} {r['config']:<20} {r['qps']:9.0f} QPS "
                  f"R={r['recall']:.5f} peak={r['gpu_peak_mib']:.1f} MiB C={r['C']}")
        else:
            print(f"{prefix} no feasible tested configuration")
    if args.csv:
        write_csv(args.csv, output)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
