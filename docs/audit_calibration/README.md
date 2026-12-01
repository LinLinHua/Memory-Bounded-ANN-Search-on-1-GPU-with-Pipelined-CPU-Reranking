# Versioned bandwidth calibration inputs

These are byte-for-byte copies of the existing A40 reference microbenchmark CSVs in
`/project2/prasanna_933/ANN-ac/results/`, retrieved for the 2026-11-27 HS audit. The
original result files were not tracked in the final-result selection. These copies make
model/plot reproduction independent of ignored files or a user's scratch directory.
They are reference microbenchmarks, not new end-to-end audit experiment results.

| Versioned file | Original server path | Bytes | SHA-256 |
|---|---|---:|---|
| bandwidth_a40.csv | `/project2/prasanna_933/ANN-ac/results/bandwidth_a40.csv` | 1192 | `7431e1bf42c44004b19664be61649ad80f2f6871ff91660a5c72236e4c0a4099` |
| rerank_cpu_prefetch_sift.csv | `/project2/prasanna_933/ANN-ac/results/rerank_cpu_prefetch_sift.csv` | 466 | `577c97a82c5048731bed4e4a3acc69bcc2472d4238b3da99d886879ca7993b71` |

Relevant original job logs are `logs/ll_day1-13745127.out`,
`logs/ll_day1-13757823.out` (A40 device/PCIe microbenchmarks) and
`logs/rerank_a40-13744396.out` (CPU rerank microbenchmark). The bandwidth CSV contains
two sets of bandwidth observations; the model uses their median device-read rate.

## Selection and assumptions

- GPU: median of the `device_read` observations: **590.75 GB/s** (decimal GB/s).
- CPU: median of rows with largest C (**1000**), **16 threads**, **prefetch=4**:
  **24.50 GB/s**, from SIFT1M synthetic-candidate reranking. Choosing this named row
  avoids silently maximizing over all microbenchmark configurations.
- CPU rerank bandwidth on real IVF candidates, DEEP10M, or a different CPU/NUMA setup
  can differ. Cache reuse and vector reuse can make real reranking faster than this
  simple streaming model; instruction/selection/launch overhead can make it slower.
- The code-streaming model assumes equal IVF list sizes and counts compressed code
  payload only. It omits metadata, norms, correction factors, query/centroid work,
  selection, host/device copies and cache behavior. It is not a strict time bound.
- Candidate throughput is measured; stage-sum/ideal-overlap throughput is estimated
  from separately measured stage totals. No working pipeline is established by these
  calibration files or the max-of-stages formula.
- CSV fields named `mb` use MiB where used for allocation sizes; bandwidth `gbs` is
  decimal GB/s. Model calculations convert bytes / (GB/s * 1e6) to milliseconds.

Both `scripts/bandwidth_model.py` and `scripts/plot_audit_analysis.py` resolve this
directory relative to their script location, independently of the current directory.
Override it with `--calibration-dir PATH` only when deliberately using another
recorded calibration. `--results` selects comparison results and is not a calibration
lookup path.
