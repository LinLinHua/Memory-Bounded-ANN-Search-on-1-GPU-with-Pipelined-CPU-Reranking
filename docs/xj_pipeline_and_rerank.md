# CPU Rerank and Pipeline (XJ)

This chapter covers the CPU side of the search: the exact rerank, where its time goes compared with
reranking on the GPU, how much the CPU–GPU pipeline gains, and what the GPU memory budget allows.
All numbers come from one NVIDIA A40 node (CARC b11-09, 2 × 16-core AMD EPYC 7313) with 16 CPU
cores, 10,000 queries and nprobe 64. Rerank breakdown, scaling and serial baseline: job 14870665
(Nov 25, 2026). Pipeline and budget: jobs 15009265 and 15009266 (Nov 27, 2026), measured as in
`docs/measurement.md` (memory baseline with cuBLAS loaded, `CUDA_MODULE_LOADING=EAGER`,
`gpu_peak_mb` sampled every 0.1 ms, batches up to all 10,000 queries). Tables come from
`python3 scripts/xj_summary.py`; the CSVs are in `results/`.

## 1. Summary

- **Reranking belongs on the CPU.** For C ≥ 50 the CPU rerank beats the GPU reading the same
  vectors over PCIe: 134 ms against 230 ms for 10,000 DEEP10M queries at C = 1,000. The GPU spends
  99% of its time on PCIe; sending the candidate IDs to the CPU costs 1.5 ms.
- **The pipeline raises throughput by up to 1.71 times** (1.46–1.71 on DEEP10M, 1.32–1.50 on SIFT1M,
  batch 64–1,024) when the rerank is a large share of the work (1-bit codes, C = 1,000), 3–10% below
  what the formula predicts. With 4-bit codes
  and C = 100 on DEEP10M the rerank is small and the gain is at most 1.19 times.
- **It needs micro-batches.** With all 10,000 queries in one call (the second batch setting of
  `docs/measurement.md`) there is nothing to overlap and the speedup is 1.00.
- **It does not lower latency.** Each batch still passes through both stages in order; under the
  pipeline its latency stays the same or rises (1.4 times on SIFT1M at batch 1,024).
- **Under a tight budget, 1-bit codes with CPU rerank lose little.** At 1/8 of the raw DEEP10M size
  only the 1-bit index fits (peak 382 MiB measured), and it still reaches 46,200 queries/s, 6% below
  the best setting at any budget (48,900). 8-bit codes never win.
- End to end, the pipelined search is **7,600 times faster** than the serial exact search on DEEP10M
  (recall@10 0.985) and 1,570 times on SIFT1M (0.995).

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

`src/bench_rerank_breakdown.cu` takes real 1-bit candidates from the scan and splits each path:

| Part | CPU path | GPU path |
|---|---|---|
| Candidate IDs | copied GPU → host (nq × C × 4 bytes) | none, they are already on the GPU |
| Fetch vectors | gather from DRAM | read over PCIe |
| Distances | SIMD on the CPU | warp per candidate |
| Results | none, already on the host | copied GPU → host (nq × 10 × 8 bytes) |

The fetch time is measured by difference: the same rerank runs again with every candidate remapped
to the first 256 vectors, which stay in cache (CPU) or in GPU memory (GPU).

DEEP10M, 10,000 queries (ms):

| C | Recall@10 | CPU: IDs | CPU: gather | CPU: compute | **CPU total** | GPU: PCIe | GPU: compute | **GPU total** |
|---|---|---|---|---|---|---|---|---|
| 10 | 0.387 | 0.02 | 0.6 | 2.8 | 3.4 | 2.3 | 0.3 | **2.6** |
| 50 | 0.757 | 0.08 | 1.2 | 7.7 | **9.0** | 11.6 | 0.4 | 12.0 |
| 100 | 0.870 | 0.16 | 4.1 | 11.5 | **15.7** | 22.8 | 0.5 | 23.3 |
| 200 | 0.937 | 0.31 | 12.1 | 15.5 | **27.8** | 45.4 | 0.7 | 46.1 |
| 500 | 0.975 | 0.77 | 46.3 | 22.6 | **69.7** | 113.3 | 1.4 | 114.7 |
| 1,000 | 0.984 | 1.53 | 103.2 | 29.8 | **134.5** | 227.0 | 2.5 | 229.6 |

- The GPU is limited by PCIe: zero-copy reads reach 17 GB/s on DEEP10M (384-byte vectors) and
  12–17 GB/s on SIFT1M (512-byte vectors), below the 26 GB/s of a bulk pinned copy, because each
  read is a small random access.
- The CPU gathers at 37 GB/s at C = 1,000 (DEEP10M), about half the STREAM triad bandwidth with
  16 threads (72 GB/s), as expected for random 384-byte reads.
- Only for C ≤ 20, when there is almost nothing to fetch, does the GPU win, by under 1 ms.
- The rerank grows linearly with C, so the candidate count the scan needs for a target recall sets
  its cost: 1-bit codes need C ≈ 1,000 for recall 0.98 on DEEP10M.

## 4. Pipeline (result 4)

`src/bench_pipeline.cu` runs the same micro-batches two ways:

- **Sequential:** scan batch b, then rerank batch b.
- **Pipelined:** a scan thread runs the GPU scan of batch b+1 while the OpenMP team reranks batch b.
  Two candidate buffers form a queue of depth 1. The scan thread waits on the GPU with blocking
  synchronization, so it does not spin on a core the rerank needs; the rerank team gets 15 threads
  in both modes. The timer runs from the queries in host memory to the reranked top-10 in host
  memory: the region of `docs/measurement.md` plus the rerank. (A scan thread was used instead of more CUDA streams because the scanner
  synchronizes at the end of each batch; a second set of work buffers would also cost GPU memory.)

**Correctness.** One extra pipelined run keeps the candidates it reranked; reranking them again
afterwards gives bit-identical results in every setting, so the pipeline has no races. Sequential and
pipelined runs differ in 0.05–1.3% of result entries, with the same recall, because the scan is not
deterministic: when estimates tie at the C-th place, which ones are kept depends on the order of
atomic updates (more ties with 4-bit codes).

The expected speedup is (T_scan + T_rerank) / max(T_scan, T_rerank), from the sequential stage
times. DEEP10M:

| Codes, C | Batch | Sequential QPS | Pipelined QPS | Speedup | Predicted | P50 latency seq → pipe (ms) |
|---|---|---|---|---|---|---|
| 1-bit, 1,000 | 1 | 1,853 | 2,224 | 1.20 | 1.22 | 0.52 → 0.55 |
| 1-bit, 1,000 | 64 | 23,336 | 37,966 | 1.63 | 1.69 | 2.72 → 2.80 |
| 1-bit, 1,000 | 128 | 26,331 | 45,097 | **1.71** | 1.80 | 4.82 → 4.16 |
| 1-bit, 1,000 | 256 | 30,575 | 46,219 | 1.51 | 1.63 | 7.92 → 8.04 |
| 1-bit, 1,000 | 1,024 | 32,752 | 47,778 | 1.46 | 1.62 | 30.2 → 30.1 |
| 1-bit, 1,000 | 10,000 | 32,058 | 32,578 | 1.02 | 1.58 | 312 → 307 |
| 4-bit, 100 | 1 | 2,799 | 2,797 | 1.00 | 1.06 | 0.36 → 0.36 |
| 4-bit, 100 | 64 | 33,604 | 39,724 | 1.18 | 1.24 | 1.89 → 1.94 |
| 4-bit, 100 | 128 | 37,028 | 44,035 | **1.19** | 1.27 | 3.42 → 3.55 |
| 4-bit, 100 | 256 | 39,406 | 46,190 | 1.17 | 1.27 | 6.44 → 6.66 |
| 4-bit, 100 | 1,024 | 45,405 | 48,733 | 1.07 | 1.16 | 21.4 → 22.1 |
| 4-bit, 100 | 10,000 | 47,198 | 47,355 | 1.00 | 1.10 | 212 → 211 |

- The gain is largest when the two stages take similar time (1-bit, batch 128: 211 ms scan,
  169 ms rerank). With 4-bit codes the rerank is 10–25% of the work, so there is little to hide.
- **Batch 10,000 gains nothing:** one batch has no next batch to scan while it is reranked. The
  pipeline therefore needs the queries split into micro-batches, and batch 128–1,024 is the useful
  range (large enough to fill the GPU, small enough to leave many batches).
- At batch 64–1,024 the measured speedup stays 3–10% below the prediction because the stages slow
  each other down: on SIFT1M the scan takes 11–18% longer when the rerank runs beside it
  (79 → 88 ms at batch 1,024, 91 → 107 ms at batch 256), as both draw on host memory and the CPU.
  On DEEP10M it does not.
- At batch 1 the GPU is underused (one query per launch) and throughput is 2–4 thousand queries/s
  in either mode.
- **Batch 16 is left out of the table.** There the sequential rerank is much slower than the same
  rerank inside the pipeline (DEEP10M, 1-bit: 654 ms against 194 ms) and varies between runs
  (232–654 ms), probably because the OpenMP threads fall asleep during each short scan and must be
  woken for every batch, while in the pipeline they stay busy. The measured speedup then exceeds the
  prediction (2.39 against 1.75), which says more about the sequential baseline than the pipeline.
- On SIFT1M the pattern is the same (1-bit, C = 1,000: 1.50 times at batch 64, 1.34 at 1,024), but
  there the rerank is the longer stage from batch 64 on (about 245 ms against 80–150 ms of scan), so
  the pipeline is limited by the CPU.

**Latency.** The pipeline overlaps different batches, so it helps throughput only. On SIFT1M with
1-bit codes, P50 latency at batch 1,024 rises from 33 ms to 47 ms: the rerank is the slower stage
(249 ms against 79 ms of scan), so each scanned batch waits in the queue until the rerank of the
previous batch is done, and the scan itself runs slower beside the rerank. To lower the latency
of one query, its own rerank would have to be split across threads, which this design does not do.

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

| C | Prefetch | 2 threads | 4 | 8 | 16 | GB/s at the best |
|---|---|---|---|---|---|---|
| 100 | off | 1.87 | 2.62 | 5.15 | 6.41 | 21.2 |
| 100 | 4 ahead | 1.83 | 2.35 | 4.64 | 6.34 | 25.2 |
| 1,000 | off | 1.86 | 3.05 | 6.22 | 4.79 | 29.3 (8 threads) |
| 1,000 | 4 ahead | 2.04 | 2.95 | 6.13 | 6.30 | 27.9 |

- The rerank is memory-bound: scaling flattens past 8 threads at 20–30 GB/s of random gathers.
- Prefetch helps one thread by 17–29% at C = 100 and matters little once many threads keep the
  memory system busy.
- **These CPU numbers are noisy.** The debug node was shared with other jobs, which compete for
  memory bandwidth: the same SIFT1M rerank took 126 ms in an earlier run (job 14842004) and 297 ms in
  this one, and 16 threads were sometimes slower than 8. Only 16 of the 32 cores could be requested,
  so scaling across both sockets is untested.

End to end, against the serial exact search (`src/serial_bruteforce.cpp`, one thread; 6.4 queries/s
on DEEP10M over 1,000 queries, 49.7 on SIFT1M):

| Dataset | Setting | Recall@10 | Pipelined QPS | Speedup |
|---|---|---|---|---|
| DEEP10M | 4-bit, C = 100, batch 1,024 | 0.985 | 48,733 | 7,586 |
| DEEP10M | 1-bit, C = 1,000, batch 1,024 | 0.984 | 47,778 | 7,437 |
| SIFT1M | 4-bit, C = 100, batch 1,024 | 0.995 | 77,910 | 1,567 |
| SIFT1M | 1-bit, C = 1,000, batch 1,024 | 0.995 | 40,786 | 820 |

## 7. Limits

- CPU timings vary up to 2 times between runs on the shared debug node; a run on an otherwise idle
  node would make results 3 and 5 firmer. Three pipeline runs on Nov 27 (jobs 15005900, 15005901,
  15007185) overlapped a 12-core job on the same node and are not used: the SIFT1M rerank took up to
  four times longer. The runs used here shared the node with one 4-core job.
- Scaling is measured up to 16 threads (one socket).
- Latency is the per-batch service time with all queries available at the start, not latency under
  an arrival process.
- The pipeline does not lower single-query latency; splitting one query's rerank across threads
  would.

## 8. Reproduce

    sbatch scripts/xj_pipeline_a40.sbatch   # rerank breakdown, pipeline, scaling, serial baseline
    sbatch scripts/xj_budget_a40.sbatch     # pipeline under the GPU memory budget
    python3 scripts/xj_summary.py           # tables for results 3, 4 and 5 and the budget table

On the debug partition: `sbatch --partition=debug --time=01:00:00 --cpus-per-task=16 ...`.
