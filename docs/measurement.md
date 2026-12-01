# How we measure (all GPU benchmarks)

The comparison uses a common semantic boundary: host queries to host candidate IDs and
estimated distances. It measures the documented implementations and wrappers, including
their host overhead; it does not make their internal operations or transfer bytes identical.
The full audit runner is `scripts/audit_benchmarks_a40.sbatch`.

## The timed region

| Rule | Value |
|---|---|
| Hardware | one NVIDIA A40 per job; every method within a dataset shares its allocation; datasets may use different nodes |
| Queries | all 10,000 of the dataset's query file |
| Start of the timer | queries in host memory (pinned where the library allows it) |
| End of the timer | candidate ids and distances back in host memory |
| Inside the timer | query upload, coarse search, scan, top-C, result download |
| Outside the timer | index build, exact rerank, recall, correctness checks |
| Batch | queries per search call: 128, and all 10,000 in one call (`batch 0` in the baseline CSVs) |
| Repetitions | one warm-up, then the median of 5 runs |
| Parameters | nprobe 64; C 100 (1-bit and RaBitQ also C 1000) |
| Clock | host wall clock around the whole loop (`steady_clock` / `perf_counter`), after the GPU finishes |

The upload and download must be inside the timer because our pipeline reranks on the CPU: the
candidates have to reach host memory, whoever produces them.

## What we compare

The fixed-parameter comparison pairs our scalar codes with Faiss GPU IVF-SQ8/SQ4 and our
1-bit codes with cuVS IVF-RaBitQ, with FP32 IVF-Flat as reference. The November 27 audit
additionally includes Faiss/cuVS IVF-PQ at d/2, d/4 and d/8 bytes per vector in its finite-grid
budget comparison. A speed ratio against SQ or RaBitQ does not establish superiority over
all ANN methods. CAGRA and cuVS CPU refinement are outside this implemented audit grid.

The audit uses batch128, nprobe16/32/64/128 and C100/1000 for our methods, cuVS and Faiss PQ;
Faiss SQ/Flat uses C100 (the installed Faiss GPU SQ implementation fails for k>512).
Actual recall is retained and configurations are selected at common lower-bound targets
0.90/0.95/0.99, rather than calling slightly different recalls exactly equal.

## Per benchmark

| Benchmark | Owner | Upload timed | Download timed | Batch option |
|---|---|---|---|---|
| `src/bench_scan.cu` (ours) | LL | yes (pinned staging buffer) | yes | `--batch` |
| `src/cuvs_baseline.py` | LL | yes with `--transfer 1` (default since Nov 25) | yes | `--batch` (0 = all) |
| `src/faiss_baseline.py` | HS | yes (Faiss GPU takes host arrays) | yes | `--batch` (0 = all) |
| `src/cuvs_rabitq_bench.cu` | HS | yes with `--transfer 1` (default since Nov 25) | yes | `--batch` (0 = all) |

`--transfer 0` in the two cuVS benchmarks reproduces the older numbers, where the queries were on
the GPU before timing started and (cuvs_baseline only) the results stayed there.

## Recall and memory

- Recall@10 is computed after CPU FP32 full-vector reranking of each method's own C
  candidates, outside timing. Separate implementations and tie policies are used. Own
  CPU/GPU consistency checks use identical candidate inputs; they do not assert identical
  neighbor sets across independently trained baseline indexes.
- `codes_mb`: n × bytes per vector of codes only (n·d·bits/8). The same definition in
  every CSV, for comparing index sizes.
- Each benchmark samples whole-device memory through `cudaMemGetInfo`, then subtracts
  its documented pre-index baseline:
  1. Incremental baseline: device memory in use after runtime/cuBLAS initialization
     (Faiss's GPU k-means performs this before its baseline). Each library can retain
     different handle/runtime state; the excluded number is not an identical fixed
     overhead. Ours also allocates GPU-rerank validation buffers before its baseline;
     those buffers are excluded because they are not used by candidate search. In the audit,
     cuVS's temporary full-vector construction copy is freed before search, and resident
     query buffers used by search are counted. Index and search workspace allocated
     above the chosen baseline count, including retained library allocations.
  2. No warm-up index before the baseline: a throwaway index leaves cuVS's workspace allocated
     (about 640 MB for IVF-RaBitQ) and would hide it from every later number
     (`scripts/ll_rabitq_warmup_a40.sbatch` measured this; speed was the same either way).
  3. `gpu_index_mb`: in use once the index is ready, minus the baseline. Ours allocates its work
     buffers with the index, so for ours this includes them.
  4. `gpu_peak_mb`: the highest reading during one extra, untimed warmed search of all
     queries at the benchmark's batch size, minus the baseline. A sampler thread requests
     100-microsecond sleeps; actual cadence depends on OS scheduling and, for Python,
     interpreter/library behavior. This sampled incremental footprint includes resident
     index/query/work buffers, not the whole process or an allocator high-water mark.
  Run with `CUDA_MODULE_LOADING=EAGER` so kernel code is in the baseline. Ours also reports
  `index_mb` and `work_mb` from `DeviceBudget`, which counts allocations routed through
  the own scanner allocator exactly; hidden library/validation allocations are outside that counter.

- Memory columns named `*_mb` use MiB; bandwidth uses decimal GB/s. Whole-device readings
  assume no other process uses the GPU. Sampling can miss brief or nonrepeated peaks in
  the extra replay, so this is not a proof of every instantaneous
  allocation satisfying a hard cap. Budget plots filter sampled peaks; representative
  allocator fit/rejection tests are recorded separately.
- The audit creates a fresh process/scanner for each own-method configuration, and a fresh
  process per cuVS/RaBitQ method/nprobe/C pair. This avoids oversized scan workspaces or
  another index's retained library state. Faiss uses a fresh process per encoding/C, no
  temporary-memory pool, and increasing nprobe. Existing CSVs are never reused for a replay.
- Faiss top-10 numerical distance checks against CPU float64 use
  `abs(error) <= 1e-6 + 1e-4*abs(reference)`
  in squared-L2 units. Neighbor boundary ties independently use relative1e-4 at the actual
  boundary; an exact zero boundary admits only exact zero distances.

## What still differs

- Each library trains its own coarse k-means (ours: `ivf_build`; Faiss: seed 1234, 1M sample;
  cuVS: its own), so the lists differ slightly. Compare at matching recall, not only matching
  nprobe.
- Ours copies pageable host queries into pinned staging and copies staged outputs to caller
  arrays inside its wall timer. Python cuVS and RaBitQ prepare pinned query arrays before
  timing; Faiss receives NumPy host arrays and handles staging internally.
- Ours preallocates/reuses output buffers. Baseline timings include their API allocations,
  Python batching and concatenation where used. These wrapper costs are part of the
  measured implementations, not isolated scan-kernel speed.
- Ours downloads 32-bit IDs; Faiss's API and RaBitQ return 64-bit IDs. All download FP32
  estimates too, so the same output semantics do not imply identical PCIe byte counts.
- Ours holds batch-sized device queries; RaBitQ holds the entire query set on device even
  while processing batches. Both actual search-buffer policies count toward their peaks.
- FP32 full-vector reranking uses separate C++/SIMD, NumPy or C++ implementations with
  different summation and ID tie-breaking. It is outside candidate timing; numerical and
  boundary-tie checks establish the stated agreement, not bit-identical shared code.
- Own component CUDA-event times are from the last measured repetition; total `scan_ms`
  is the median host wall time. Component sums need not equal that median exactly.
- The end-to-end pipeline (XJ, `src/bench_pipeline.cu`, CPU rerank overlapped with the GPU) times
  the same region plus the rerank, and measures memory the same way. It also runs micro-batches
  (1 … 1,024) besides 128 and 10,000, because one batch of 10,000 leaves nothing to overlap. See
  `docs/xj_pipeline_and_rerank.md`.
