#!/usr/bin/env python3
"""LL: measured error of the 8-, 4- and 1-bit codes of one IVF index (CPU only, numpy).

For a random sample of base vectors, rebuild the residual r = x - c and decode each code
exactly as ivf_build.cu stores it:
  8-bit: r_hat_j = sq_min_j + code8_j * sq_step8_j
  4-bit: r_hat_j = sq_min_j + code4_j * sq_step4_j   (dim j low nibble, j+1 high nibble)
  1-bit: sign of (r R) per dimension, i.e. direction R * sign / sqrt(d)
and report, per code size:
  cos     = cos(r, r_hat)                       (1-bit: equals the stored factors1, checked)
  relerr  = ||r - r_hat|| / ||r||               (1-bit: best scale, = sqrt(1 - cos^2))
  derr    = relative error of the squared distance ||q - x||^2 to the vector's own list,
            for sampled real queries (8/4-bit: decoded vector; 1-bit: RaBitQ estimate with
            exact query, i.e. <r_hat_unit, q - c> / cos)
Writes <out>_codes_summary.csv and <out>_codes_hist.csv (cos histograms, 200 bins on [0.5, 1]).
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np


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
    ap.add_argument('--sample', type=int, default=200_000)
    ap.add_argument('--max-base', type=int, default=0)
    ap.add_argument('--seed', type=int, default=451)
    a = ap.parse_args()
    t0 = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ld = lambda name, dt: np.fromfile(os.path.join(a.index, name), dtype=dt)

    base, d = vectors(a.base, a.max_base)
    queries, dq = vectors(a.query)
    assert dq == d
    offsets, ids = ld('list_offsets.i64', '<i8'), ld('ids.i32', '<i4')
    n, L = ids.size, offsets.size - 1
    assert base.shape[0] == n, f'base has {base.shape[0]} rows, index {n}; set --max-base'
    cent = ld('centroids.f32', '<f4').reshape(L, d).astype(np.float64)
    R = ld('rotation.f32', '<f4').reshape(d, d).astype(np.float64)
    factors1 = ld('factors1.f32', '<f4')
    smin = ld('sq_min.f32', '<f4').astype(np.float64)
    st8 = ld('sq_step8.f32', '<f4').astype(np.float64)
    st4 = ld('sq_step4.f32', '<f4').astype(np.float64)
    c8 = np.memmap(os.path.join(a.index, 'codes8.u8'), dtype='u1', mode='r').reshape(n, d)
    c4 = np.memmap(os.path.join(a.index, 'codes4.u8'), dtype='u1', mode='r').reshape(n, d // 2)

    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(n, size=min(a.sample, n), replace=False))
    lists = np.searchsorted(offsets, rows, side='right') - 1
    x = np.asarray(base[ids[rows].astype(np.int64)], dtype=np.float64)
    r = x - cent[lists]
    norm = np.linalg.norm(r, axis=1)
    keep = norm > 0
    rows, lists, r, norm = rows[keep], lists[keep], r[keep], norm[keep]
    print(f'n={n:,} d={d} lists={L} sample={rows.size:,}', flush=True)

    # decode 8- and 4-bit residuals
    r8 = smin + np.asarray(c8[rows], dtype=np.float64) * st8
    b4 = np.asarray(c4[rows])
    lv = np.empty((rows.size, d), dtype=np.float64)
    lv[:, 0::2] = b4 & 0x0F
    lv[:, 1::2] = b4 >> 4
    r4 = smin + lv * st4
    # 1-bit: unit direction R sign(r R) / sqrt(d)  (sign(0) -> +1, as in the build)
    s = np.where(r @ R >= 0, 1.0, -1.0)
    u1 = (s @ R.T) / math.sqrt(d)

    def cos_of(rh):
        return (r * rh).sum(1) / (norm * np.linalg.norm(rh, axis=1))

    cos = {8: cos_of(r8), 4: cos_of(r4), 1: (r * u1).sum(1) / norm}
    check = float(np.max(np.abs(cos[1] - factors1[rows])))
    print(f'1-bit check: max |cos - factors1| = {check:.2e}', flush=True)
    relerr = {8: np.linalg.norm(r - r8, axis=1) / norm, 4: np.linalg.norm(r - r4, axis=1) / norm,
              1: np.sqrt(np.clip(1 - cos[1] ** 2, 0, None))}

    # squared-distance error for real queries against vectors of one list each
    qi = rng.integers(0, queries.shape[0], size=rows.size)
    q = np.asarray(queries[qi], dtype=np.float64)
    qc = q - cent[lists]                                # query relative to the list centroid
    true_d = ((qc - r) ** 2).sum(1)
    est = {8: ((qc - r8) ** 2).sum(1), 4: ((qc - r4) ** 2).sum(1)}
    ip1 = (u1 * qc).sum(1) / cos[1] * norm              # RaBitQ unbiased estimate of <r, qc>
    est[1] = (qc ** 2).sum(1) + norm ** 2 - 2 * ip1
    derr = {b: np.abs(est[b] - true_d) / true_d for b in (8, 4, 1)}

    def pct(v, p):
        return f'{np.percentile(v, p):.5f}'

    summ = [['n', n], ['d', d], ['sample', rows.size], ['factors1_max_abs_diff', f'{check:.3e}']]
    for b in (8, 4, 1):
        summ += [[f'bits{b}_cos_mean', f'{cos[b].mean():.5f}'], [f'bits{b}_cos_p5', pct(cos[b], 5)],
                 [f'bits{b}_relerr_mean', f'{relerr[b].mean():.5f}'], [f'bits{b}_relerr_p95', pct(relerr[b], 95)],
                 [f'bits{b}_dist_relerr_median', pct(derr[b], 50)], [f'bits{b}_dist_relerr_p95', pct(derr[b], 95)]]
    summ.append(['seconds', f'{time.time() - t0:.1f}'])
    with open(f'{a.out}_codes_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['metric', 'value']); w.writerows(summ)
    edges = np.linspace(0.5, 1.0, 201)
    hs = {b: np.histogram(np.clip(cos[b], 0.5, 1.0), edges)[0] for b in (8, 4, 1)}
    with open(f'{a.out}_codes_hist.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['bin_lo', 'bin_hi', 'cos8', 'cos4', 'cos1'])
        for i in range(200):
            w.writerow([f'{edges[i]:.4f}', f'{edges[i + 1]:.4f}', int(hs[8][i]), int(hs[4][i]), int(hs[1][i])])
    for k, v in summ:
        print(f'{k},{v}')


if __name__ == '__main__':
    main()
