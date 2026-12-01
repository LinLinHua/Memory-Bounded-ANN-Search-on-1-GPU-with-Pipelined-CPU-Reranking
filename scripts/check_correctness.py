#!/usr/bin/env python3
"""Check ground truth against Faiss exact search (HS).

Neighbor sets use the proposal's relative 1e-4 boundary-tie rule, with no
artificial distance floor: if the boundary is zero, only zero-distance vectors
are ties. Faiss's FP32 squared distances are separately checked against CPU
float64 recomputation using abs(error) <= distance_atol + 1e-4 * abs(reference).
The default absolute allowance is 1e-6 squared-L2 units, for cancellation of
unit-scale norms at exact/near-zero DEEP distances. This numerical allowance is
NOT used to turn distinct neighbors into boundary ties. Both error measures
and the chosen policy are printed and, with --json, retained as JSON.

  python scripts/check_correctness.py --base B --query Q --gt name=path ...
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

TOL = 1e-4
DISTANCE_ATOL = 1e-6


def load(path, dtype):
    """Read and validate .fvecs/.ivecs or .fbin/.ibin containers."""
    dtype = np.dtype(dtype).newbyteorder("<")
    if str(path).endswith("vecs"):
        raw = np.fromfile(path, dtype="<i4")
        if raw.size == 0 or raw[0] <= 0:
            raise ValueError(f"{path}: missing/invalid vector dimension")
        d = int(raw[0])
        if raw.size % (d + 1):
            raise ValueError(f"{path}: truncated vector records")
        rows = raw.reshape(-1, d + 1)
        if np.any(rows[:, 0] != d):
            raise ValueError(f"{path}: inconsistent record dimensions")
        return rows[:, 1:].view(dtype).copy()
    header = np.fromfile(path, dtype="<i4", count=2)
    if len(header) != 2 or np.any(header <= 0):
        raise ValueError(f"{path}: missing/invalid shape header")
    n, d = map(int, header)
    if Path(path).stat().st_size != 8 + n * d * dtype.itemsize:
        raise ValueError(f"{path}: file size differs from its header")
    return np.fromfile(path, dtype=dtype, offset=8, count=n * d).reshape(n, d)


def exact_dist(base, q, ids):
    diff = base[ids].astype(np.float64) - q.astype(np.float64)
    return np.einsum("ij,ij->i", diff, diff)


def distance_errors(observed, reference, atol=DISTANCE_ATOL):
    """Elementwise FP32-distance check, separate from neighbor-set tie policy."""
    observed, reference = np.asarray(observed), np.asarray(reference)
    error = np.abs(observed - reference)
    allowed = atol + TOL * np.abs(reference)
    good = np.isfinite(observed) & np.isfinite(reference) & (reference >= 0) & (error <= allowed)
    return good, error, allowed


def validate_ids(ids, n, label):
    if np.any((ids < 0) | (ids >= n)):
        raise ValueError(f"{label}: invalid database IDs")
    if ids.shape[1] > 1 and np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError(f"{label}: repeated IDs within a neighbor list")


def compare(base, queries, a, b, k, mismatches=None):
    """Count equal sets, legitimate boundary ties and genuine differences.

    Only symmetric-difference IDs at the actual kth boundary can be ties.
    In particular, two zero boundaries compare to zero, not a denominator floor.
    """
    same = ties = bad = 0
    worst = None
    for qi in range(len(queries)):
        sa, sb = a[qi, :k], b[qi, :k]
        if set(sa) == set(sb):
            same += 1
            continue
        da, db = exact_dist(base, queries[qi], sa), exact_dist(base, queries[qi], sb)
        kth_a, kth_b = float(da.max()), float(db.max())
        boundary = max(kth_a, kth_b)
        tolerance = TOL * boundary
        only = np.array(sorted(set(sa) ^ set(sb)), dtype=np.int64)
        d_only = exact_dist(base, queries[qi], only)
        if (np.isfinite(boundary) and abs(kth_a - kth_b) <= tolerance
                and np.all(np.isfinite(d_only))
                and np.all(np.abs(d_only - boundary) <= tolerance)):
            ties += 1
        else:
            bad += 1
            detail = (qi, sorted(map(int, set(sa) - set(sb)))[:3],
                      sorted(map(int, set(sb) - set(sa)))[:3])
            if worst is None:
                worst = detail
            if mismatches is not None:
                mismatches.append(dict(query=qi, boundary_a=kth_a, boundary_b=kth_b,
                                       only_ids=only.tolist(), only_distances=d_only.tolist()))
    return same, ties, bad, worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--gt", action="append", required=True, help="name=path, may repeat")
    p.add_argument("--k", type=int, default=100, help="depth compared (also k = 10)")
    p.add_argument("--distance-atol", type=float, default=DISTANCE_ATOL,
                   help="absolute FP32 squared-distance tolerance; never used for neighbor ties")
    p.add_argument("--json", default="", help="save complete validation summary and mismatch details")
    p.add_argument("--save-reference", default="", help="save Faiss IDs and distances as a compressed npz")
    a = p.parse_args()
    if a.k < 10 or not np.isfinite(a.distance_atol) or a.distance_atol < 0:
        p.error("k must be >= 10 and distance-atol must be finite and nonnegative")
    import faiss  # comparator unit tests do not require a GPU Faiss installation

    base = load(a.base, np.float32)
    queries = load(a.query, np.float32)
    n, d = base.shape
    if queries.shape[1] != d or a.k > n:
        raise ValueError("query dimensions or requested search depth are invalid")
    print(f"faiss {faiss.__version__}, base {n} x {d}, queries {len(queries)}")
    print(f"distance policy: abs(error) <= {a.distance_atol:g} + {TOL:g} * abs(float64 reference)")
    print(f"neighbor ties: relative {TOL:g} at the actual boundary; zero boundary requires exact zero")

    res = faiss.StandardGpuResources()
    index = faiss.GpuIndexFlatL2(res, d)
    index.add(base)
    t0 = time.perf_counter()
    dist, ids = index.search(queries, a.k)
    print(f"Faiss GpuIndexFlatL2 top-{a.k}: {time.perf_counter() - t0:.2f} s")
    del index
    validate_ids(ids, n, "Faiss")
    if a.save_reference:
        np.savez_compressed(a.save_reference, ids=ids, squared_distances=dist)

    summary = dict(faiss=faiss.__version__, base=a.base, query=a.query, n=n, d=d,
                   nq=len(queries), k=a.k, distance_atol=a.distance_atol, rtol=TOL, checks=[])
    ok_all = True

    def report(name, ok, detail, **data):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
        summary["checks"].append(dict(name=name, passed=bool(ok), detail=detail, **data))

    max_abs = max_positive_rel = max_ratio = 0.0
    failed = []
    zeros = 0
    for qi in range(len(queries)):
        ref = exact_dist(base, queries[qi], ids[qi, :10])
        good, error, allowed = distance_errors(dist[qi, :10], ref, a.distance_atol)
        max_abs = max(max_abs, float(np.max(error)))
        positive = ref > 0
        if np.any(positive):
            max_positive_rel = max(max_positive_rel, float(np.max(error[positive] / ref[positive])))
        zeros += int(np.sum(ref == 0))
        ratio = np.divide(error, allowed, out=np.full_like(error, np.inf), where=allowed > 0)
        ratio[(allowed == 0) & (error == 0)] = 0
        max_ratio = max(max_ratio, float(np.max(ratio)))
        if not np.all(good):
            failed.append(dict(query=qi, ids=ids[qi, :10][~good].tolist(),
                               observed=dist[qi, :10][~good].tolist(), reference=ref[~good].tolist()))
    report("Faiss distances vs float64", not failed,
           f"max absolute error {max_abs:.2e}; max relative error on positive references "
           f"{max_positive_rel:.2e}; max error/tolerance {max_ratio:.3g}; exact-zero distances {zeros}",
           max_absolute_error=max_abs, max_positive_relative_error=max_positive_rel,
           max_error_over_tolerance=max_ratio, exact_zero_count=zeros, mismatches=failed)

    for spec in a.gt:
        name, path = spec.split("=", 1)
        gt = load(path, np.int32).astype(np.int64)
        if len(gt) < len(queries) or gt.shape[1] < 10:
            raise ValueError(f"{name}: ground truth is too small")
        gt = gt[:len(queries)]
        validate_ids(gt, n, name)
        for k in sorted({10, min(a.k, gt.shape[1])}):
            mismatches = []
            same, ties, bad, worst = compare(base, queries, ids, gt, k, mismatches)
            detail = f"top-{k}: {same} identical, {ties} differ only by ties, {bad} differ"
            if worst:
                detail += f" (first: query {worst[0]}, Faiss only {worst[1]}, {name} only {worst[2]})"
            report(f"Faiss vs {name}", bad == 0, detail, k=k, identical=same, ties=ties,
                   mismatches=mismatches)

    summary["passed"] = ok_all
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL CORRECTNESS CHECKS PASSED" if ok_all else "SOME CORRECTNESS CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
