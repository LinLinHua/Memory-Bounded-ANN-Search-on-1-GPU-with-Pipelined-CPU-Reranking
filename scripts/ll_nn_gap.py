#!/usr/bin/env python3
"""LL: why 1-bit codes lose neighbors -- estimate error against the gap between true neighbors.

For a random sample of queries, exact brute-force search over the whole base gives the true
1,000 nearest neighbors and their squared distances d_1 <= ... <= d_1000. For those neighbors
the 8-, 4- and 1-bit codes of the index are decoded (as in ivf_build.cu) and their distance
estimates computed (1-bit: RaBitQ unbiased estimate with an exact query). Reported per query,
all in units of d_10 (the true 10th-nearest squared distance):
  gap_k     = (d_k - d_10) / d_10, k = 20, 50, 100, 300, 1000   -- room before a neighbor drops out
  err_b     = median over the true top 10 of |d_hat - d| / d_10 -- estimate error at the top
  lost_b@C  = fraction of the true top 10 whose estimate ranks below C among the 1,000 nearest
              (a lower bound on the candidates the GPU scan loses at that C)
Writes <out>_gap_summary.csv and <out>_gap_queries.csv.
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np

K = 1000


def vectors(path, limit=0):
    path = Path(path)
    if path.suffix == '.fvecs':
        raw = np.memmap(path, dtype='<i4', mode='r')
        d = int(raw[0])
        v = raw.reshape(-1, d + 1)[:, 1:].view('<f4')
    elif path.suffix == '.fbin':
        n, d = map(int, np.fromfile(path, dtype='<i4', count=2))
        v = np.memmap(path, dtype='<f4', mode='r', offset=8, shape=(n, d))
    else:
        raise ValueError('need .fvecs or .fbin')
    return (v[:limit] if limit else v), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--query', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--nq', type=int, default=200)
    ap.add_argument('--max-base', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=500_000)
    ap.add_argument('--seed', type=int, default=451)
    a = ap.parse_args()
    t0 = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ld = lambda name, dt: np.fromfile(os.path.join(a.index, name), dtype=dt)

    base, d = vectors(a.base, a.max_base)
    queries, _ = vectors(a.query)
    N = base.shape[0]
    rng = np.random.default_rng(a.seed)
    qsel = np.sort(rng.choice(queries.shape[0], size=min(a.nq, queries.shape[0]), replace=False))
    q = np.asarray(queries[qsel], dtype=np.float32)
    nq = q.shape[0]

    # ---- exact top-K by brute force (float32 scan, exact float64 recompute at the end)
    best_d = np.full((nq, K), np.inf, dtype=np.float32)
    best_i = np.zeros((nq, K), dtype=np.int64)
    qn = (q * q).sum(1)
    for s in range(0, N, a.chunk):
        x = np.asarray(base[s:s + a.chunk], dtype=np.float32)
        dist = (x * x).sum(1)[None, :] - 2.0 * (q @ x.T) + qn[:, None]
        cd = np.concatenate([best_d, dist], 1)
        ci = np.concatenate([best_i, np.broadcast_to(np.arange(s, s + x.shape[0]), dist.shape)], 1)
        part = np.argpartition(cd, K - 1, axis=1)[:, :K]
        best_d = np.take_along_axis(cd, part, 1)
        best_i = np.take_along_axis(ci, part, 1)
        if (s // a.chunk) % 4 == 0:
            print(f'  scanned {min(s + a.chunk, N):,} / {N:,}  ({time.time() - t0:.0f}s)', flush=True)
    xt = np.asarray(base[best_i.ravel()], dtype=np.float64).reshape(nq, K, d)
    true_d = ((xt - q[:, None, :].astype(np.float64)) ** 2).sum(2)
    order = np.argsort(true_d, 1)
    true_d = np.take_along_axis(true_d, order, 1)
    best_i = np.take_along_axis(best_i, order, 1)
    xt = np.take_along_axis(xt, order[:, :, None], 1)
    d10 = true_d[:, 9]

    # ---- decode the codes of these neighbors
    offsets, ids = ld('list_offsets.i64', '<i8'), ld('ids.i32', '<i4')
    n, L = ids.size, offsets.size - 1
    assert n == N, f'index has {n} rows, base {N}; set --max-base'
    pos_of = np.empty(n, dtype=np.int64)
    pos_of[ids.astype(np.int64)] = np.arange(n)
    pos = pos_of[best_i.ravel()]
    lst = np.searchsorted(offsets, pos, side='right') - 1
    cent = ld('centroids.f32', '<f4').reshape(L, d).astype(np.float64)
    R = ld('rotation.f32', '<f4').reshape(d, d).astype(np.float64)
    factors1 = ld('factors1.f32', '<f4').astype(np.float64)
    smin = ld('sq_min.f32', '<f4').astype(np.float64)
    st8 = ld('sq_step8.f32', '<f4').astype(np.float64)
    st4 = ld('sq_step4.f32', '<f4').astype(np.float64)
    c8 = np.memmap(os.path.join(a.index, 'codes8.u8'), dtype='u1', mode='r').reshape(n, d)
    c4 = np.memmap(os.path.join(a.index, 'codes4.u8'), dtype='u1', mode='r').reshape(n, d // 2)
    srt = np.argsort(pos)                                    # read the memmaps in order
    def rows_of(mm):
        out = np.empty((pos.size, mm.shape[1]), dtype=mm.dtype)
        out[srt] = mm[pos[srt]]
        return out
    c = cent[lst]
    r = xt.reshape(-1, d) - c                                # true residual
    norm = np.linalg.norm(r, axis=1)
    qc = np.repeat(q.astype(np.float64), K, axis=0) - c
    r8 = smin + rows_of(c8).astype(np.float64) * st8
    b4 = rows_of(c4)
    lv = np.empty((pos.size, d), dtype=np.float64)
    lv[:, 0::2] = b4 & 0x0F
    lv[:, 1::2] = b4 >> 4
    r4 = smin + lv * st4
    sgn = np.where(r @ R >= 0, 1.0, -1.0)
    u1 = (sgn @ R.T) / math.sqrt(d)
    f1 = factors1[pos]
    check = float(np.max(np.abs((r * u1).sum(1) / np.maximum(norm, 1e-30) - f1)[norm > 0]))
    est = {8: ((qc - r8) ** 2).sum(1), 4: ((qc - r4) ** 2).sum(1),
           1: (qc ** 2).sum(1) + norm ** 2
              - 2 * np.where(norm > 0, (u1 * qc).sum(1) * norm / np.where(f1 > 0, f1, 1.0), 0.0)}  # r = 0: exact
    est = {b: v.reshape(nq, K) for b, v in est.items()}
    print(f'1-bit check: max |cos - factors1| = {check:.2e}', flush=True)

    ks = (20, 50, 100, 300, 1000)
    gap = {k: (true_d[:, k - 1] - d10) / d10 for k in ks}
    err = {b: np.median(np.abs(est[b][:, :10] - true_d[:, :10]), 1) / d10 for b in (8, 4, 1)}
    errp95 = {b: np.percentile(np.abs(est[b][:, :10] - true_d[:, :10]), 95, axis=1) / d10 for b in (8, 4, 1)}
    Cs = (10, 100, 300, 1000)
    lost = {}
    for b in (8, 4, 1):
        rank = np.argsort(np.argsort(est[b], 1), 1)          # rank of each neighbor by its estimate
        for C in Cs:
            lost[(b, C)] = (rank[:, :10] >= C).mean(1) if C < K else np.zeros(nq)

    summ = [['n', N], ['d', d], ['queries', nq], ['factors1_max_abs_diff', f'{check:.3e}'],
            ['d10_median', f'{np.median(d10):.6g}']]
    for k in ks:
        summ.append([f'gap{k}_median', f'{np.median(gap[k]):.4f}'])
    for b in (8, 4, 1):
        summ += [[f'bits{b}_err_top10_median', f'{np.median(err[b]):.4f}'],
                 [f'bits{b}_err_top10_p95_median', f'{np.median(errp95[b]):.4f}']]
        for C in Cs[:-1]:
            summ.append([f'bits{b}_lost_at_C{C}_mean', f'{lost[(b, C)].mean():.4f}'])
    summ.append(['seconds', f'{time.time() - t0:.1f}'])
    with open(f'{a.out}_gap_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['metric', 'value']); w.writerows(summ)
    with open(f'{a.out}_gap_queries.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query', 'd10'] + [f'gap{k}' for k in ks] + [f'err{b}' for b in (8, 4, 1)]
                   + [f'lost{b}_C{C}' for b in (8, 4, 1) for C in Cs[:-1]])
        for i in range(nq):
            w.writerow([int(qsel[i]), f'{d10[i]:.6g}'] + [f'{gap[k][i]:.5f}' for k in ks]
                       + [f'{err[b][i]:.5f}' for b in (8, 4, 1)]
                       + [f'{lost[(b, C)][i]:.2f}' for b in (8, 4, 1) for C in Cs[:-1]])
    for k, v in summ:
        print(f'{k},{v}')


if __name__ == '__main__':
    main()
