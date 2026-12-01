# Memory-Bounded ANN Search on a Single GPU with Pipelined CPU Reranking

EE 451 course project. Approximate nearest-neighbor search where the GPU holds only a
compressed index under a fixed memory budget, and the CPU reranks the GPU's candidates
with the full-precision vectors kept in host memory.

Team: Lin Lin (LL, GPU kernels) · Xinyi (XJ, CPU rerank / pipeline) · He Sui (HS, data / baselines)

## How a query runs

1. **Coarse search (GPU):** find the nprobe closest IVF lists.
2. **Scan (GPU):** estimate distances from 8-, 4- or 1-bit codes; keep the best C candidates.
3. **Rerank (CPU):** exact distances for those C candidates; return the top 10.

## Layout

| Path | What it is |
|---|---|
| src/serial_bruteforce.cpp | Serial exact search, the correctness and speedup baseline |
| src/gpu_bruteforce.cu | GPU exact search (cuBLAS GEMM + top-k); also writes ground truth |
| src/ivf_build.cu | GPU k-means and IVF index with 8/4/1-bit codes |
| src/ivf_scan.cu | GPU coarse search, scan kernels and top-C |
| src/cpu_rerank.cpp, src/gpu_rerank.cu | CPU rerank (OpenMP + SIMD) and GPU zero-copy rerank |
| src/device_budget.h | Caps allocations routed through our scanner allocator; runtime/validation/hidden-library allocations are outside that counter |
| src/bench_scan.cu | Candidate benchmark, separately timed rerank and correctness checks |
| src/bench_pipeline.cu | Sequential vs pipelined search, throughput and per-batch latency |
| src/bench_rerank_breakdown.cu | CPU vs GPU rerank on real candidates, split into parts; OpenMP scaling |
| src/build_ivf.py, src/ref_scan.py | NumPy reference for the same index format |
| scripts/ | CARC job scripts (A40) and data preparation |
| docs/deep10m.md | How DEEP10M is prepared |
| docs/ll_kernels_and_analysis.md | GPU kernels and performance analysis (report chapter) |
| docs/xj_pipeline_and_rerank.md | CPU rerank and pipeline (report chapter) |
| TODO.md | Task list and owners |

## Run on CARC

Data lives in data/ (not in Git): SIFT1M in data/sift, DEEP10M in data/deep10m
(see docs/deep10m.md). From the project root:

    sbatch scripts/ll_day1_a40.sbatch     # bandwidth + GPU brute force on SIFT1M
    sbatch scripts/ll_day7_a40.sbatch     # build the SIFT1M index, end-to-end check
    sbatch scripts/ll_deep10m_a40.sbatch  # DEEP10M ground truth, index, end-to-end check
    sbatch scripts/rerank_a40.sbatch      # CPU vs GPU rerank on synthetic candidates
    sbatch scripts/xj_pipeline_a40.sbatch # rerank breakdown, pipeline, scaling, serial baseline
    python3 scripts/xj_summary.py         # tables for results 3, 4 and 5

Logs go to logs/, result tables (CSV) to results/.

## Audited HS workflow (27 November 2026)

See `docs/hs_audit_20261127.md` for the per-task record and `docs/interfaces.md` for
IDs, file formats, padding and result semantics. Data and full correctness validation
passed. The CPU/GPU overlap pipeline (XJ, `src/bench_pipeline.cu`) was merged after the audit and
is outside its scope; see `docs/xj_pipeline_and_rerank.md`.

The audit repairs baseline timing/memory accounting, zero-distance correctness checks,
process isolation and failure handling. Original result files are historical evidence;
the corrected curated comparison is `results/audit_final/`. SIFT retry15006097 and
DEEP14998177 both completed successfully, followed by CPU postprocessing15006098.
The curator verified all 216 configurations (108 per dataset), their source hashes,
allocation metadata and required evidence. Each dataset ran all methods on one A40
with 12 CPUs on b11-09; the two datasets used different physical A40 UUIDs, recorded
in the manifest. Old and failed-run CSVs are excluded from this final comparison.

The failed SIFT14998176 attempt and cancelled postprocessing14998787 remain in the
audit trail. The conda PATH repair, old/new hashes and five real nested-import checks
are preserved, including the documented repair before DEEP's helper stage. See
`results/audit_final/analysis_summary.md`, `manifest.json` and the provenance directory.
Numerical budget/model analysis is complete. The server explicitly skipped plotting
because Matplotlib was absent; three PNG/PDF figures were subsequently generated
locally from the final curated inputs and passed visual QA after caption/legend fixes.
The Google report is synchronized with the verified SIFT/DEEP audit tables and model
limits; its read-back export was checked and all seven original images were retained.
This later plot/report work is distinct from the server's numerical postprocessing.
See [the updated report](https://docs.google.com/document/d/1c0hgiz4XD2yDa8OuQ_wCwCOAx3ZG_79KqPbW2r-Vgnc/edit).

With the existing CARC data/indexes and `envs/faiss`, `envs/cuvs` installed:

```bash
bash scripts/reproduce_hs_audit.sh
```

This submits data/build checks, dependent A40 correctness, two complete dataset jobs,
then a CPU curation/analysis job that requires both dataset jobs to succeed. It prints
job IDs and a unique output path. Do not also curate into that path while the dependent
job is pending. Plot generation is explicitly skipped if Matplotlib is unavailable;
the numerical curation/analysis is still required. The completed audit used performance
jobs15006097/14998177 and postprocessing15006098,
with `afterok:15006097:14998177`. No recovery or duplicate replay is needed for those
results. Future invocations submit a fresh six-job dependency chain and use new
output paths; postprocessing does not automatically rewrite the Google report.

Each measured own-method configuration gets its own scanner process. The library replay
uses isolated cuVS/RaBitQ processes and fresh Faiss encodings/candidate-count processes.
The complete audit grid has 216 GPU configurations across SIFT1M/DEEP10M at batch128,
nprobe16/32/64/128 and C100/1000 (Faiss SQ/Flat C100; PQ also C1000). The workflow keeps
source hashes, environment locks, validation JSON and job-specific output directories.
It refuses duplicate/malformed measurements before publishing a curated comparison.

Candidate QPS includes query upload and ID/distance download, but excludes exact CPU
rerank. CPU component sums and ideal-overlap rates are estimates, not pipeline results.
Memory columns named `*_mb` are MiB and budget tables filter the sampled incremental
search footprint. This is not a whole-program allocator high-water mark.
Representative allocator acceptance/rejection tests are additional checks. See
`docs/measurement.md` for numerical tolerances and the limits of 0.1ms peak sampling.
The model's small reference CSVs and hashes are packaged in `docs/audit_calibration/`.
