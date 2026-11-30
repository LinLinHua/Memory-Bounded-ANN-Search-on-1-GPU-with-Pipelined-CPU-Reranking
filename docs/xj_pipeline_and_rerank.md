# CPU Rerank and Pipeline (XJ)

This chapter covers the CPU side of the search: the exact rerank, where its time goes compared with
reranking on the GPU, how much the CPU–GPU pipeline gains, and what the GPU memory budget allows.
All numbers come from one NVIDIA A40 node (CARC b11-09, 2 × 16-core AMD EPYC 7313) with 16 CPU
cores, 10,000 queries and nprobe 64. Rerank breakdown, scaling and pipeline: job 15082652
(Nov 29, 2026), every code (8-, 4- and 1-bit) at C = 100 and 1,000, in one run. Serial baseline: a
separate run (Nov 28, 2026). Budget: jobs 15009265 and 15009266 (Nov 27, 2026). All are measured as
in `docs/measurement.md` (memory baseline with cuBLAS loaded, `CUDA_MODULE_LOADING=EAGER`,
`gpu_peak_mb` sampled every 0.1 ms, batches up to all 10,000 queries). The CSVs are in `results/`;
where a CSV holds several runs, the last row for each setting is the one used.

## 1. Summary

- **On DEEP10M, reranking belongs on the CPU.** For C ≥ 50 the CPU rerank beats the GPU reading the
  same vectors over PCIe: 120 ms against 229 ms for 10,000 queries at C = 1,000. The GPU spends 99%
  of its time on PCIe; sending the candidate IDs to the CPU costs 1.5 ms. On SIFT1M the CPU wins for
  C = 100 to 500, but the GPU wins at C = 50 and C = 1,000 (212 against 243 ms).
- **The pipeline gains only when the rerank is about as long as the scan.** At batch 128 with
  C = 1,000 it is 1.21–1.57 times faster than the sequential run that scans all batches and then
  reranks once, 3–7% below the ideal. With C = 100 the rerank is 20–27 ms against 89–439 ms of scan,
  and the change is −2% to +13%.
- **It needs micro-batches.** With all 10,000 queries in one batch there is nothing to overlap and
  the speedup is 1.00–1.01.
- **It does not lower latency.** Each batch still passes through both stages in order.
- **Under a tight budget, 1-bit codes with CPU rerank lose little.** At 1/8 of the raw DEEP10M size
  only the 1-bit index fits (peak 382 MiB measured), and it still reaches 46,200 queries/s, 6% below
  the best setting at any budget (48,900). 8-bit codes never win.
- End to end, the pipelined search is **7,550 times faster** than the serial exact search on DEEP10M
  (recall@10 0.985) and 1,550 times on SIFT1M (0.995). The serial baseline comes from a separate run.

## 2. Rerank

The GPU returns C candidate IDs per query. The rerank computes their exact distances from the full
FP32 vectors and keeps the 10 nearest.

- **CPU** (`src/cpu_rerank.cpp`): OpenMP over queries with dynamic scheduling, an `omp simd`
  distance loop, and a sorted array of 10 for the top-k. Each thread prefetches the vector four
  candidates ahead, because candidate vectors are scattered across host memory.
- **GPU** (`src/gpu_rerank.cu`): one block per query, one warp per candidate, reading the vectors
  over PCIe from pinned host memory (zero-copy), since the budget leaves no room for them on the GPU.

Both return the same neighbors up to ties (relative distance error at most 1e-4) in every run.

## 3. Where the rerank time goes (result 3)

`src/bench_rerank_breakdown.cu` takes real candidates from the scan and splits each path:

| Part | CPU path | GPU path |
|---|---|---|
| Candidate IDs | copied GPU → host (nq × C × 4 bytes) | none, they are already on the GPU |
| Fetch vectors | gather from DRAM | read over PCIe |
| Distances | SIMD on the CPU | warp per candidate |
| Results | none, already on the host | copied GPU → host (nq × 10 × 8 bytes) |

The fetch time is measured by difference: the same rerank runs again with every candidate remapped
to the first 256 vectors, which stay in cache (CPU) or in GPU memory (GPU).

DEEP10M, 1-bit candidates, 10,000 queries (ms):

| C | Recall@10 | CPU: IDs | CPU: gather | CPU: compute | **CPU total** | GPU: PCIe | GPU: compute | **GPU total** |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.387 | 0.02 | 0.5 | 2.7 | 3.2 | 2.3 | 0.3 | **2.6** |
| 20 | 0.554 | 0.03 | 0.7 | 4.4 | 5.2 | 4.6 | 0.3 | **4.9** |
| 50 | 0.757 | 0.08 | 1.1 | 7.6 | **8.8** | 11.4 | 0.4 | 11.9 |
| 100 | 0.870 | 0.15 | 3.2 | 10.6 | **13.9** | 22.7 | 0.5 | 23.2 |
| 200 | 0.937 | 0.31 | 11.0 | 14.3 | **25.5** | 45.2 | 0.7 | 46.0 |
| 500 | 0.975 | 0.76 | 39.0 | 20.2 | **59.9** | 112.9 | 1.4 | 114.3 |
| 1,000 | 0.984 | 1.52 | 91.6 | 26.9 | **120.1** | 226.9 | 2.5 | 229.5 |

4-bit and 8-bit candidates give the same times within a few percent, as the full vectors are the
same.

SIFT1M, 1-bit candidates (ms, CPU / GPU): 3.3 / 2.7 at C = 10, 5.7 / 6.8 at 20, 20.5 / 19.1 at 50,
24.5 / 39.5 at 100, 56.4 / 73.9 at 200, 132.0 / 162.1 at 500, 242.7 / 212.5 at 1,000.

- The GPU is limited by PCIe: zero-copy reads reach 17 GB/s on DEEP10M (384-byte vectors) and
  13–24 GB/s on SIFT1M (512-byte vectors), because each read is a small random access.
- The CPU gathers at 42 GB/s at C = 1,000 on DEEP10M, about 58% of the STREAM triad bandwidth with
  16 threads (72 GB/s). On SIFT1M at C = 1,000 it gathers at 24 GB/s, about the same rate as the
  GPU's PCIe reads, and there the GPU is faster.
- On DEEP10M, only for C ≤ 20, when there is almost nothing to fetch, does the GPU win, by under
  1 ms.
- The rerank grows linearly with C, so the candidate count the scan needs for a target recall sets
  its cost: 1-bit codes need C ≈ 1,000 for recall 0.98 on DEEP10M.

## 4. Pipeline (result 4)

`src/bench_pipeline.cu` runs the same micro-batches three ways:

- **Sequential, per batch:** scan batch b, then rerank batch b.
- **Sequential, bulk:** scan all batches, then rerank all candidates once. This is the fastest
  sequential order, so it is the baseline for the speedup.
- **Pipelined:** a scan thread runs the GPU scan of batch b+1 while the OpenMP team reranks batch b.
  Two candidate buffers form a queue of depth 1. The scan thread waits on the GPU with blocking
  synchronization, so it does not spin on a core the rerank needs; the rerank team gets 15 threads
  in every mode. The timer runs from the queries in host memory to the reranked top-10 in host
  memory: the region of `docs/measurement.md` plus the rerank. (A scan thread was used instead of
  more CUDA streams because the scanner synchronizes at the end of each batch; a second set of work
  buffers would also cost GPU memory.)

**Correctness.** One extra pipelined run keeps the candidates it reranked; reranking them again
afterwards gives bit-identical results in all 12 settings, so the pipeline has no races. Sequential
and pipelined runs differ in 0.05–1.3% of result entries, with the same recall, because the scan is
not deterministic: when estimates tie at the C-th place, which ones are kept depends on the order of
atomic updates.

The ideal speedup is (T_scan + T_rerank) / max(T_scan, T_rerank), from the bulk stage times. Batch 128:

| Dataset | Codes, C | Scan ms | Rerank ms | Bulk kQPS | Pipelined kQPS | Speedup (ideal) |
|---|---|---|---|---|---|---|
| DEEP10M | 8-bit, 100 | 439 | 20 | 21.8 | 21.8 | 1.00 (1.05) |
| DEEP10M | 4-bit, 100 | 214 | 21 | 42.4 | 42.6 | 1.00 (1.10) |
| DEEP10M | 1-bit, 100 | 171 | 21 | 52.1 | 50.8 | 0.98 (1.12) |
| DEEP10M | 8-bit, 1,000 | 478 | 117 | 16.8 | 20.3 | 1.21 (1.25) |
| DEEP10M | 4-bit, 1,000 | 253 | 120 | 26.8 | 38.1 | 1.42 (1.48) |
| DEEP10M | 1-bit, 1,000 | 210 | 120 | 30.4 | 45.4 | 1.49 (1.57) |
| SIFT1M | 8-bit, 100 | 286 | 27 | 32.0 | 31.8 | 0.99 (1.09) |
| SIFT1M | 4-bit, 100 | 130 | 27 | 63.5 | 62.5 | 0.98 (1.21) |
| SIFT1M | 1-bit, 100 | 89 | 27 | 86.2 | 97.3 | 1.13 (1.30) |
| SIFT1M | 8-bit, 1,000 | 356 | 229 | 17.1 | 26.8 | 1.57 (1.64) |
| SIFT1M | 4-bit, 1,000 | 145 | 216 | 27.7 | 43.1 | 1.56 (1.67) |
| SIFT1M | 1-bit, 1,000 | 97 | 221 | 31.5 | 43.0 | 1.37 (1.44) |

Speedup over bulk against batch size, C = 1,000:

| Dataset | Codes | 64 | 128 | 256 | 1,024 | 10,000 |
|---|---|---|---|---|---|---|
| DEEP10M | 8-bit | 1.20 | 1.21 | 1.20 | 1.20 | 1.01 |
| DEEP10M | 4-bit | 1.35 | 1.42 | 1.41 | 1.37 | 1.01 |
| DEEP10M | 1-bit | 1.41 | 1.49 | 1.48 | 1.44 | 1.01 |
| SIFT1M | 8-bit | 1.53 | 1.57 | 1.53 | 1.50 | 1.00 |
| SIFT1M | 4-bit | 1.77 | 1.56 | 1.53 | 1.48 | 1.01 |
| SIFT1M | 1-bit | 1.46 | 1.37 | 1.33 | 1.28 | 1.01 |

With C = 100 the speedup stays between 0.86 and 1.13 at every batch size.

- The rerank time depends on C and is about the same for every code (DEEP10M about 120 ms and
  SIFT1M about 220 ms at C = 1,000); the scan time depends on the code width. The gain is largest
  when the two are close.
- On DEEP10M the scan is the longer stage in every setting. On SIFT1M with C = 1,000 the rerank is
  the longer stage, so the pipeline is limited by the CPU.
- **Batch 10,000 gains nothing:** one batch has no next batch to scan while it is reranked. The
  pipeline therefore needs the queries split into micro-batches.
- Batch 16 was run only for 1-bit C = 1,000 and 4-bit C = 100 and has no bulk baseline, so it is
  left out of the tables.

**Latency.** The pipeline overlaps different batches, so it helps throughput only. At batch 128 the
median latency of a batch is 1.6–7.7 ms pipelined against 1.4–8.4 ms when each batch is scanned and
reranked in turn; the bulk run returns nothing until the end (116–596 ms). Where the rerank is the
longer stage it rises: SIFT1M, 1-bit, C = 1,000, batch 1,024 goes from 30 ms to 44 ms, as each
scanned batch waits in the queue until the rerank of the previous batch is done.

## 5. Pipeline under the GPU memory budget

`scripts/xj_budget_a40.sbatch` repeats the pipeline with the budget set to 1/16 … 1/2 of the raw FP32
data. The index and the scan's work buffers (which grow with the batch) must fit; settings that do not
are recorded as over budget. A setting counts as fitting only if the measured `gpu_peak_mb` is also
within the budget (see the validation below). Best pipelined QPS that fits, DEEP10M (raw size
3,662 MiB), with the measured peak:

| Budget | 1-bit, C = 1,000 | 4-bit, C = 100 | 8-bit, C = 100 |
|---|---|---|---|
| 1/16 (228 MiB) | over (index alone 232 MiB) | over | over |
| 1/8 (457 MiB) | **46,159** (batch 256, 382 MiB) | over (index 498 MiB) | over |
| 1/4 (915 MiB) | 47,924 (batch 1,024, 774 MiB) | **48,791** (batch 1,024, 578 MiB) | over (index 955 MiB) |
| 1/2 (1,831 MiB) | 47,870 | **48,892** | 23,328 |

Recall@10 is 0.984 (1-bit), 0.985 (4-bit) and 0.986 (8-bit) throughout.

- **Below 1/4, 1-bit codes with CPU rerank are the only option, and they lose little**:
  46,200 queries/s at 1/8, 6% below the best setting at any budget (48,900).
- From 1/4 up, 1-bit and 4-bit codes are within 2%. 8-bit codes are half as fast even when they
  fit, because the scan reads twice the bytes of 4-bit codes.
- The budget also caps the batch: at 1/8, the 1-bit scan's work buffers for batch 1,024 (525 MiB)
  do not fit, so the pipeline runs at batch 256.
- On SIFT1M (raw 488 MiB) nothing fits at 1/16 (30 MiB) even at batch 16, because the 1-bit index
  (28 MiB) leaves no room for the work buffers; at 1/8 only 1-bit codes at batch 16 fit
  (27,053 queries/s); at 1/4, 4-bit codes fit up to batch 256 (73,134 queries/s).

**Budget validation.** The budget counts every allocation of our scanner. Even with cuBLAS in the
baseline, `cudaMemGetInfo` measures 10–16 MiB more (12 MiB for 1-bit on SIFT1M, 16 MiB on DEEP10M),
already right after the scanner is built: the scanner's own cuBLAS handle (`cublasCreate` in
`src/ivf_scan.cu`) and allocator rounding do not go through the budget. In one setting this matters:
on SIFT1M at 1/4 (122 MiB), 4-bit at batch 1,024 counts 121 MiB but measures 134 MiB, so it is
marked over budget (`over*` in the summary). Giving cuBLAS a workspace from the budget
(`cublasSetWorkspace`) and rounding each allocation up to the allocator's granularity would close
this gap.

## 6. Scaling and end-to-end speedup (result 5)

OpenMP scaling of the CPU rerank, DEEP10M, 1-bit candidates (speedup over 1 thread):

| C | Prefetch | 1 thread ms | 2 threads | 4 | 8 | 16 | GB/s at the best |
|---|---|---|---|---|---|---|---|
| 100 | off | 112 | 1.90 | 2.91 | 5.39 | 6.91 | 23.6 |
| 100 | 4 ahead | 93 | 1.88 | 2.56 | 4.72 | 6.66 | 27.6 |
| 1,000 | off | 798 | 1.89 | 2.77 | 6.19 | 5.50 | 29.8 (8 threads) |
| 1,000 | 4 ahead | 804 | 2.01 | 3.27 | 6.19 | 6.85 | 32.7 |

With 4-bit and 8-bit candidates at C = 100 (prefetch 4 ahead) the 16-thread speedup is 7.0 and 6.8.
SIFT1M, prefetch 4 ahead: 4.9 times on 16 threads at C = 100; at C = 1,000, 5.8 times on 8 threads
and 3.3 times on 16.

- The rerank is memory-bound: 16 threads give 6.7–6.9 times, at 28–33 GB/s of random gathers.
- Prefetch makes one thread 17% faster at C = 100 and does not change it at C = 1,000.
- **These CPU numbers are noisy.** The node was shared with another user's 4-core job during this
  run, and CPU timings vary up to 2 times between runs. Only 16 of the 32 cores could be requested,
  so scaling across both sockets is untested.

End to end, against the serial exact search (`src/serial_bruteforce.cpp`, one thread; 6.4 queries/s
on DEEP10M over 1,000 queries, 49.7 on SIFT1M, measured in a separate run):

| Dataset | Setting | Recall@10 | Pipelined QPS | Speedup |
|---|---|---|---|---|
| DEEP10M | 4-bit, C = 100, batch 1,024 | 0.985 | 48,517 | 7,553 |
| DEEP10M | 1-bit, C = 1,000, batch 1,024 | 0.984 | 47,875 | 7,453 |
| SIFT1M | 4-bit, C = 100, batch 1,024 | 0.995 | 76,946 | 1,547 |
| SIFT1M | 1-bit, C = 1,000, batch 1,024 | 0.995 | 44,528 | 895 |

## 7. Limits

- CPU timings vary up to 2 times between runs on the shared node; job 15082652 shared it with one
  4-core job. A run on an otherwise idle node would make results 3 and 5 firmer, in particular the
  SIFT1M numbers at C = 1,000 (GPU rerank faster, 3.3 times on 16 threads).
- The serial baseline was measured in a separate run from the pipeline.
- Scaling is measured up to 16 threads (one socket).
- Latency is the per-batch service time with all queries available at the start, not latency under
  an arrival process.
- The pipeline does not lower single-query latency; splitting one query's rerank across threads
  would.

## 8. Reproduce

    sbatch scripts/xj_pipeline_a40.sbatch   # rerank breakdown, pipeline, scaling, serial baseline
    sbatch scripts/xj_budget_a40.sbatch     # pipeline under the GPU memory budget
    python3 scripts/xj_slides.py            # slides from the CSVs

On the debug partition: `sbatch --partition=debug --time=01:00:00 --cpus-per-task=16 ...`.
