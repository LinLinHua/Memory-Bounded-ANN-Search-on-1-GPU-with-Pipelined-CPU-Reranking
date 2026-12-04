"""End-to-end timing for the library baselines: their GPU candidates, then the same CPU rerank our
pipeline uses (src/cpu_rerank.cpp through libcpu_rerank.so, built from src/cpu_rerank_capi.cpp), with
the same team size as bench_pipeline (OMP_NUM_THREADS - 1), k = 10 and prefetch distance 4.

Sequential per batch, like our pipeline's sequential mode: for each batch of queries, the library
returns C candidates on the host, then the OpenMP team reranks that batch to the top 10. The timed
region runs from the queries on the host to the final top 10 on the host, one warm-up, median of reps.
"""
import csv
import ctypes
import os
import time

import numpy as np


class Reranker:
    def __init__(self, lib_path, base, threads=0):
        self.lib = ctypes.CDLL(lib_path)  # foreign calls release the GIL
        # Same team as bench_pipeline: all OpenMP threads minus one, unless given.
        if threads <= 0:
            threads = max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 2)) - 1)
        self.threads = threads
        self.lib.cpu_rerank_set_threads.argtypes = [ctypes.c_int]
        self.lib.cpu_rerank_set_threads(threads)
        f = self.lib.cpu_rerank_c
        f.restype = None
        f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_int, ctypes.c_int] + \
            [ctypes.c_void_p] * 2
        self.base = np.ascontiguousarray(base, dtype=np.float32)
        self.d = self.base.shape[1]

    def __call__(self, queries, cand, k=10, prefetch=4):
        q = np.ascontiguousarray(queries, dtype=np.float32)
        c = np.ascontiguousarray(cand, dtype=np.int32)  # -1 padding stays -1
        nq, C = c.shape
        ids = np.empty((nq, k), dtype=np.int32)
        dist = np.empty((nq, k), dtype=np.float32)
        self.lib.cpu_rerank_c(self.base.ctypes.data, q.ctypes.data, c.ctypes.data, self.d, nq, C, k,
                              prefetch, ids.ctypes.data, dist.ctypes.data)
        return ids


def timed(fn, reps):
    """One warm-up, then the median wall time of reps runs (ms); returns (last result, ms)."""
    out = fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return out, float(np.median(times))


def append_row(path, row):
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
