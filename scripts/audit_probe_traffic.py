#!/usr/bin/env python3
"""CPU reconstruction of IVF probed-list traffic; not measured GPU DRAM traffic.

Reconstructs coarse nearest centroids in float64, then sums selected list lengths.
GPU FP32 GEMM rounding/tie breaking can choose a different boundary list, so the
reported visited-vector counts are a diagnostic proxy, not an exact GPU trace.
Reads only centroids, list offsets, metadata and query vectors; no base/code scan.
Run on an allocated CPU compute node. Memory is bounded by the query chunk size.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def queries(path):
    path = Path(path)
    if path.suffix == '.fvecs':
        raw = np.memmap(path, dtype='<i4', mode='r')
        d = int(raw[0])
        if d <= 0 or raw.size % (d+1):
            raise ValueError('invalid fvecs shape')
        raw = raw.reshape(-1, d+1)
        if not np.all(raw[:, 0] == d):
            raise ValueError('inconsistent fvecs dimension headers')
        return raw[:, 1:].view('<f4')
    if path.suffix == '.fbin':
        n, d = map(int, np.fromfile(path, dtype='<i4', count=2))
        if n <= 0 or d <= 0 or path.stat().st_size != 8+n*d*4:
            raise ValueError('invalid fbin shape/size')
        return np.memmap(path, dtype='<f4', mode='r', offset=8, shape=(n, d))
    raise ValueError('queries must be fvecs or fbin')


def reconstruct(centroids, offsets, query_vectors, probes, chunk):
    n, lists = int(offsets[-1]), len(centroids)
    lengths = np.diff(offsets)
    max_probe = max(probes)
    if min(probes) < 1 or max_probe >= lists:
        raise ValueError('need 1 <= nprobe < nlist for boundary diagnostics')
    counts = {p: [] for p in probes}
    exact_ties = {p: 0 for p in probes}
    small_gaps = {p: 0 for p in probes}
    c = np.asarray(centroids, dtype=np.float64)
    cnorm = np.einsum('ij,ij->i', c, c)
    for start in range(0, len(query_vectors), chunk):
        q = np.asarray(query_vectors[start:start+chunk], dtype=np.float64)
        if not np.isfinite(q).all():
            raise ValueError('non-finite query vector')
        distances = np.einsum('ij,ij->i', q, q)[:, None] + cnorm[None, :] - 2*(q @ c.T)
        np.maximum(distances, 0, out=distances)
        # Full stable sort gives deterministic centroid-ID tie breaking on CPU.
        selected = np.argsort(distances, axis=1, kind='stable')[:, :max_probe+1]
        selected_distances = np.take_along_axis(distances, selected, axis=1)
        cumulative = np.cumsum(lengths[selected[:, :max_probe]], axis=1, dtype=np.int64)
        for probe in probes:
            counts[probe].append(cumulative[:, probe-1])
            gap = selected_distances[:, probe] - selected_distances[:, probe-1]
            exact_ties[probe] += int(np.count_nonzero(gap == 0))
            # Explicit heuristic flag, not a proven bound on SGEMM error.
            threshold = 1e-5 * np.maximum(selected_distances[:, probe-1], 1.0)
            small_gaps[probe] += int(np.count_nonzero(gap <= threshold))
    rows = []
    for probe in probes:
        visited = np.concatenate(counts[probe])
        uniform = n*probe/lists
        rows.append(dict(n=n, nlist=lists, nq=len(query_vectors), nprobe=probe,
                         total_visited_vectors=int(visited.sum()),
                         uniform_total_vectors=len(query_vectors)*uniform,
                         uniform_vectors_per_query=uniform,
                         visited_vectors_mean=float(visited.mean()),
                         visited_vectors_median=float(np.median(visited)),
                         visited_vectors_p95=float(np.percentile(visited, 95)),
                         visited_vectors_p99=float(np.percentile(visited, 99)),
                         visited_vectors_min=int(visited.min()), visited_vectors_max=int(visited.max()),
                         visited_to_uniform_ratio=float(visited.mean()/uniform),
                         exact_boundary_tie_queries=exact_ties[probe],
                         small_boundary_gap_queries=small_gaps[probe],
                         small_gap_rule='gap<=1e-5*max(kth_float64_distance,1)',
                         list_size_min=int(lengths.min()), list_size_max=int(lengths.max()),
                         list_size_mean=float(lengths.mean()),
                         list_size_cv=float(lengths.std()/lengths.mean()),
                         reconstruction='CPU_float64_centroid_search_proxy_not_GPU_DRAM_counters'))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--nprobe', default='16,32,64,128')
    p.add_argument('--chunk', type=int, default=256)
    p.add_argument('--max-queries', type=int, default=10000)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    a = p.parse_args()
    if not 1 <= a.chunk <= 2048 or not 1 <= a.max_queries <= 10000:
        p.error('chunk must be 1..2048 and max-queries 1..10000')
    start = time.perf_counter()
    meta = json.loads((a.index/'meta.json').read_text())
    n, d, lists = int(meta['n']), int(meta['d']), int(meta['nlist'])
    centroids = np.fromfile(a.index/'centroids.f32', dtype='<f4')
    offsets = np.fromfile(a.index/'list_offsets.i64', dtype='<i8')
    if centroids.size != lists*d or offsets.size != lists+1:
        raise ValueError('index file sizes do not match meta.json')
    centroids = centroids.reshape(lists, d)
    if not np.isfinite(centroids).all() or offsets[0] != 0 or offsets[-1] != n or np.any(np.diff(offsets) < 0):
        raise ValueError('invalid centroids or list offsets')
    q = queries(a.queries)[:a.max_queries]
    if q.shape[1] != d:
        raise ValueError('query/index dimensions differ')
    rows = reconstruct(centroids, offsets, q, sorted(set(map(int, a.nprobe.split(',')))), a.chunk)
    paths = [a.index/'meta.json', a.index/'centroids.f32', a.index/'list_offsets.i64', a.queries]
    manifest = dict(dataset=a.dataset, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    host=platform.node(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    script_sha256=sha256(__file__), numpy=np.__version__,
                    blas_threads={name:os.environ.get(name) for name in
                                  ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
                    chunk=a.chunk, max_queries=a.max_queries, actual_nq=len(q), dimension=d,
                    inputs=[dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path)) for path in paths],
                    caveat='CPU float64 reconstruction; GPU FP32 boundary ties may differ. '
                           'Visited vectors are a traffic proxy, not physical DRAM reads.',
                    wall_seconds=time.perf_counter()-start, summary=rows)
    for row in rows:
        row.update(dataset=a.dataset, d=d, script_sha256=manifest['script_sha256'],
                   centroids_sha256=manifest['inputs'][1]['sha256'],
                   queries_sha256=manifest['inputs'][3]['sha256'])
        print(json.dumps(row), flush=True)
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with a.csv.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'wrote {a.csv} and {a.manifest}', flush=True)


if __name__ == '__main__':
    main()
