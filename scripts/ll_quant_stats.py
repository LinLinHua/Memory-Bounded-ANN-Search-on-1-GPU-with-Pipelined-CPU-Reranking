#!/usr/bin/env python3
"""LL: measured statistics behind Fig. 2 of the report (CPU only, reads an existing IVF index).

1. Rotation (1-bit codes). For a random sample of base vectors, rebuild the residual r = x - c and
   compute cos(r, sign code) = |r'|_1 / (sqrt(d) |r'|) both without rotation (r' = r) and with the
   index's random rotation (r' = r R, as in ivf_build.cu). The rotated value must equal the stored
   factors1.f32 of the same row; the script checks this. Also reports how much residual energy
   sits in the largest 10% of dimensions, before and after rotation.
2. Levels (8- and 4-bit codes). Counts how often each code level is used, per dimension, over
   ALL vectors of the index (codes8.u8, codes4.u8), and how many levels hold 99% of the values.

Usage (CPU node, numpy only):
  python -u scripts/ll_quant_stats.py --base data/sift/sift_base.fvecs --index data/sift/ivf1024 \
      --out results/quant_stats/sift
Writes <out>_summary.csv, <out>_cos_hist.csv, <out>_energy.csv, <out>_levels8.csv, <out>_levels4.csv.
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np


def base_vectors(path):
    path = Path(path)
    if path.suffix == '.fvecs':
        raw = np.memmap(path, dtype='<i4', mode='r')
        d = int(raw[0])
        raw = raw.reshape(-1, d + 1)
        return raw[:, 1:].view('<f4'), d
    if path.suffix == '.fbin':
        n, d = map(int, np.fromfile(path, dtype='<i4', count=2))
        return np.memmap(path, dtype='<f4', mode='r', offset=8, shape=(n, d)), d
    raise ValueError('base must be .fvecs or .fbin')


def load(index, name, dtype):
    return np.fromfile(os.path.join(index, name), dtype=dtype)


def write_rows(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True, help='output prefix, e.g. results/quant_stats/sift')
    ap.add_argument('--sample', type=int, default=200_000)
    ap.add_argument('--max-base', type=int, default=0, help='rows of the base file the index was built on')
    ap.add_argument('--seed', type=int, default=451)
    ap.add_argument('--chunk', type=int, default=200_000)
    a = ap.parse_args()
    t0 = time.time()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    base, d = base_vectors(a.base)
    if a.max_base:
        base = base[:a.max_base]
    offsets = load(a.index, 'list_offsets.i64', '<i8')
    ids = load(a.index, 'ids.i32', '<i4')
    n, L = ids.size, offsets.size - 1
    cent = load(a.index, 'centroids.f32', '<f4').reshape(L, d)
    R = load(a.index, 'rotation.f32', '<f4').reshape(d, d)
    factors1 = load(a.index, 'factors1.f32', '<f4')
    assert offsets[-1] == n == factors1.size, (offsets[-1], n, factors1.size)
    assert base.shape[0] == n, f'base has {base.shape[0]} rows, index {n}; set --max-base'
    rot_is_identity = bool(np.allclose(R, np.eye(d), atol=1e-6))
    print(f'n={n:,} d={d} lists={L} rotation={"identity" if rot_is_identity else "random"}', flush=True)

    # ---------------- 1. rotation: cos(r, sign code) with and without R
    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(n, size=min(a.sample, n), replace=False))
    lists = np.searchsorted(offsets, rows, side='right') - 1
    x = np.asarray(base[ids[rows].astype(np.int64)], dtype=np.float64)
    r = x - cent[lists].astype(np.float64)
    norm = np.linalg.norm(r, axis=1)
    keep = norm > 0
    r, norm, rows = r[keep], norm[keep], rows[keep]
    rr = r @ R.astype(np.float64)
    cos_none = np.abs(r).sum(1) / (math.sqrt(d) * norm)
    cos_rot = np.abs(rr).sum(1) / (math.sqrt(d) * norm)
    check = float(np.max(np.abs(cos_rot - factors1[rows])))
    print(f'factors1 check: max |cos_rot - factors1| = {check:.2e} over {rows.size:,} rows', flush=True)

    def top_share(v):  # fraction of |r|^2 in the largest ceil(0.1 d) coordinates, per vector
        k = math.ceil(0.1 * d)
        e = np.sort(v * v, axis=1)[:, ::-1]
        return e[:, :k].sum(1) / e.sum(1)

    share_none, share_rot = top_share(r), top_share(rr)
    edges = np.linspace(0, 1, 101)
    h_none, _ = np.histogram(cos_none, edges)
    h_rot, _ = np.histogram(cos_rot, edges)
    write_rows(f'{a.out}_cos_hist.csv', ['bin_lo', 'bin_hi', 'count_none', 'count_rot'],
               [[f'{edges[i]:.2f}', f'{edges[i + 1]:.2f}', int(h_none[i]), int(h_rot[i])] for i in range(100)])
    # mean energy share of each dimension, sorted from largest to smallest
    en_none = np.sort(((r * r) / (norm[:, None] ** 2)).mean(0))[::-1]
    en_rot = np.sort(((rr * rr) / (norm[:, None] ** 2)).mean(0))[::-1]
    write_rows(f'{a.out}_energy.csv', ['rank', 'share_none', 'share_rot'],
               [[i + 1, f'{en_none[i]:.6f}', f'{en_rot[i]:.6f}'] for i in range(d)])

    def q(v, p):
        return f'{np.percentile(v, p):.4f}'

    summary = [['n', n], ['d', d], ['lists', L], ['sample', rows.size],
               ['index_rotation', 'identity' if rot_is_identity else 'random'],
               ['factors1_max_abs_diff', f'{check:.3e}'],
               ['sqrt_2_over_pi', f'{math.sqrt(2 / math.pi):.4f}']]
    for name, v in (('cos_none', cos_none), ('cos_rot', cos_rot)):
        summary += [[f'{name}_mean', f'{v.mean():.4f}'], [f'{name}_std', f'{v.std():.4f}'],
                    [f'{name}_p1', q(v, 1)], [f'{name}_p5', q(v, 5)], [f'{name}_p50', q(v, 50)],
                    [f'{name}_p95', q(v, 95)]]
    summary += [['top10pct_dims_energy_none_mean', f'{share_none.mean():.4f}'],
                ['top10pct_dims_energy_rot_mean', f'{share_rot.mean():.4f}']]

    # ---------------- 2. levels: how often each code level is used, per dimension, all vectors
    c8 = np.memmap(os.path.join(a.index, 'codes8.u8'), dtype='u1', mode='r').reshape(n, d)
    c4 = np.memmap(os.path.join(a.index, 'codes4.u8'), dtype='u1', mode='r').reshape(n, d // 2)
    cnt8 = np.zeros(d * 256, dtype=np.int64)
    cnt4 = np.zeros(d * 16, dtype=np.int64)
    off8 = (np.arange(d, dtype=np.int64) * 256)[None, :]
    off4 = (np.arange(d, dtype=np.int64) * 16)[None, :]
    for s in range(0, n, a.chunk):
        b8 = np.asarray(c8[s:s + a.chunk], dtype=np.int64)
        cnt8 += np.bincount((b8 + off8).ravel(), minlength=d * 256)
        b4 = np.asarray(c4[s:s + a.chunk])
        lv = np.empty((b4.shape[0], d), dtype=np.int64)
        lv[:, 0::2] = b4 & 0x0F           # dimension j   (low nibble, as packed in ivf_build.cu)
        lv[:, 1::2] = b4 >> 4             # dimension j+1 (high nibble)
        cnt4 += np.bincount((lv + off4).ravel(), minlength=d * 16)
    cnt8 = cnt8.reshape(d, 256)
    cnt4 = cnt4.reshape(d, 16)
    assert int(cnt8.sum()) == n * d and int(cnt4.sum()) == n * d
    write_rows(f'{a.out}_levels8.csv', ['dim'] + [f'L{k}' for k in range(256)],
               [[j] + cnt8[j].tolist() for j in range(d)])
    write_rows(f'{a.out}_levels4.csv', ['dim'] + [f'L{k}' for k in range(16)],
               [[j] + cnt4[j].tolist() for j in range(d)])

    def levels_for(cnt, frac):  # fewest levels that together hold `frac` of a dimension's values
        s = np.sort(cnt, axis=1)[:, ::-1].cumsum(1) / cnt.sum(1, keepdims=True)
        return (s < frac).sum(1) + 1

    for bits, cnt in ((8, cnt8), (4, cnt4)):
        used = (cnt > 0).sum(1)
        l99 = levels_for(cnt, 0.99)
        l90 = levels_for(cnt, 0.90)
        ends = (cnt[:, 0] + cnt[:, -1]) / cnt.sum(1)
        summary += [[f'levels{bits}_total', cnt.shape[1]],
                    [f'levels{bits}_used_median', int(np.median(used))],
                    [f'levels{bits}_for_90pct_median', int(np.median(l90))],
                    [f'levels{bits}_for_99pct_median', int(np.median(l99))],
                    [f'levels{bits}_for_99pct_min', int(l99.min())],
                    [f'levels{bits}_for_99pct_max', int(l99.max())],
                    [f'levels{bits}_end_levels_share_mean', f'{ends.mean():.2e}']]
    summary.append(['seconds', f'{time.time() - t0:.1f}'])
    write_rows(f'{a.out}_summary.csv', ['metric', 'value'], summary)
    for k, v in summary:
        print(f'{k},{v}')


if __name__ == '__main__':
    main()
