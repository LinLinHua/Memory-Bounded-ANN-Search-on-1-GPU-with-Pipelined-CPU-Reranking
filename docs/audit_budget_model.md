# HS audit: budget analysis and bandwidth model

Audit date: 2026-11-27 (America/Los_Angeles). Analysis is performed on preserved CSVs;
new GPU experiments, when available, must name their separate curated input directory.

## Defects found and corrected

1. `budget_fit.py` used old root-level `fix_*`, Faiss and cuVS CSVs rather than the final
   `audit_final/compare_<dataset>/` measurements. Those inputs predated the common host-to-host timer
   and common sampled-memory baseline. The reader now defaults only to the audited final comparison
   directory and never falls back to historical files. `--comparison-dir` selects one
   new curated directory explicitly.
2. The old script compared our `index_mb + work_mb` allocation count with baseline
   `gpu_peak_mb`, and replaced missing Faiss memory with zero. It now requires finite,
   positive measured `gpu_peak_mb` for every GPU method and fails on missing memory.
3. Batch sizes were mixed or omitted. Analysis now requires one batch size. Baseline
   `batch=0` is normalized to all `nq` queries, matching ours' `batch=10000`.
4. A common recall target was liable to be described as identical recall. Outputs preserve
   actual Recall@10, the target, the tested `nprobe` range, the candidate count and source.
   A missing feasible row is labeled `no_feasible_tested_configuration`; it does not prove
   global infeasibility. QPS is explicitly candidate search from host queries to host
   candidates, excluding exact reranking.
5. The scratch bandwidth script called `nq/max(stage times)` measured pipeline QPS.
   This has been replaced with the explicit name `ideal_overlap_qps_estimate` and a
   boolean `end_to_end_measured=False`. Stage sums and maximums use measurements of
   separate stages and omit pipeline startup/drain, scheduling and interference.
6. The former model called nominal code bytes divided by kernel time achieved GPU
   bandwidth. IVF list sizes are unequal and fused kernels also select candidates; the
   new name is `nominal_code_payload_gbs`, not a hardware-counter measurement. Code-only
   streaming omits IDs, norms, correction factors, centroids, selection and launch costs.
   It is a simplified streaming model, not a complete prediction or strict time bound;
   cache reuse or a faster effective gather rate can beat its calibration.
7. Outputs use the standard library only, avoiding an unnecessary pandas dependency.

## Reproduce and validate

From the project root:

```bash
python3 scripts/test_budget_analysis.py
python3 scripts/budget_fit.py --dataset sift --batch 128 --csv results/audit_budget_sift.csv
python3 scripts/budget_fit.py --dataset deep10m --batch 128 --csv results/audit_budget_deep10m.csv
python3 scripts/bandwidth_model.py --batch 128 --csv results/audit_bandwidth_model.csv \
  --budget-csv results/audit_model_budget_choices.csv
```

For fresh audit experiments, supply, for example:

```bash
python3 scripts/budget_fit.py --dataset deep10m --batch 128 \
  --comparison-dir results/audit_final/compare_deep10m --csv results/audit_budget_deep10m.csv
python3 scripts/bandwidth_model.py --dataset deep10m --batch 128 \
  --comparison-dir results/audit_final/compare_deep10m --csv results/audit_bandwidth_model_deep10m.csv \
  --budget-csv results/audit_model_budget_choices_deep10m.csv
```

Six regression tests passed locally (including the later no-legacy-fallback check). They verify legacy results are excluded; sampled
peak rather than code/allocation size determines feasibility; missing memory cannot
become zero; device-only or CPU-refinement timing is rejected; all-query batch aliases
match; and stage sum/max calculations retain their estimate labels and time units.

## Findings from the preserved final comparisons (nprobe 64, batch 128)

These findings describe the November 25 comparisons, not any later rerun.

- DEEP10M at Recall@10 >= 0.95: the 1/16 budget is 228.88 MiB and no tested row fits;
  our 1-bit fused index at C=1000 fits 1/8 (457.76 MiB) with sampled peak 314 MiB,
  recall 0.98359 and candidate-search throughput 49,083 QPS. The 4-bit index fits
  1/4 with peak 518 MiB, recall 0.98483 and 47,681 candidate QPS. All DEEP10M rows
  in this final comparison use nprobe=64 and fall below 0.99 recall. This is a scope
  limitation, not evidence that 0.99 is unattainable with larger nprobe.
- The fastest candidate-stage configuration need not be the fastest full search.
  DEEP10M 1-bit C=1000 has candidate/rerank times 203.736/65.589 ms; their sum implies
  37,130 QPS. 4-bit C=100 has times 209.725/7.504 ms, implying 46,034 QPS. These are
  component-sum estimates, not an end-to-end rerun. Their ideal overlap speedup bounds
  are 1.322x and 1.036x respectively; neither demonstrates a working pipeline.
- SIFT1M at Recall@10 >= 0.95: neither 1/16 nor 1/8 has a tested fit. At 1/4, 4-bit
  fused C=100 is best among our tested rows (78,876 QPS, peak 84 MiB, recall 0.99547).
  At 1/2, 1-bit select C=100 is faster for the 0.95 target (114,934 QPS, 154 MiB,
  recall 0.95917). For target 0.99 it needs C=1000 (104,125 candidate QPS).
- Model calibration is 590.75 GB/s for the GPU read microbenchmark, and 24.50 GB/s
  for CPU reranking with 16 threads, prefetch=4, C=1000, on synthetic SIFT candidates.
  Applying that CPU calibration to real DEEP candidates is a modeling assumption.
  Cache reuse, list balance, selection and metadata explain why code-only streaming
  and CPU streaming estimates may not predict the measured stages precisely.

## Limits that must remain visible

- GPU peak memory uses a 0.1 ms sampler and the documented common CUDA/cuBLAS baseline;
  very short peaks can be missed. Values labeled MB in legacy CSVs are actually MiB.
- This utility filters existing sampled peaks against B. It does not itself rerun with
  an enforced allocator limit; outputs mark `budget_check=posthoc_sampled_peak_filter`.
- `--comparison-dir` assumes the caller curated results under `docs/measurement.md`.
  CSV schemas alone cannot establish dataset hashes, exact query identity or node type.
- Comparisons cover the implemented SQ/RaBitQ and Flat families and the finite tested
  parameter grid. They do not prove optimality across all ANN algorithms (e.g. PQ/graphs).
- Final pipeline correctness, measured end-to-end QPS, P50/P99 latency, and full CPU
  thread scaling remain separate work until XJ's implementation/results are available.

## Figures

`plot_audit_analysis.py` saves PNG/PDF figures and the exact input-point/summary CSVs.
It separates measured candidate-stage curves from stage-sum and ideal-overlap estimates.
For the audited final comparison grid:

```bash
python3 -m pip install matplotlib==3.11.2
python3 scripts/plot_audit_analysis.py --output results/audit_final/figures
```

For a fresh audit grid:

```bash
python3 scripts/plot_audit_analysis.py \
  --sift-dir results/audit_final/compare_sift --deep10m-dir results/audit_final/compare_deep10m \
  --output results/audit_figures
```

The plots show per-family tested Pareto points; connecting them is a visual guide, not
an interpolated measurement. Missing budget fits are gaps, not zero-QPS results.
Local rendering used Python 3.12 and Matplotlib 3.11.2 in a temporary dependency directory.
All three preserved-result figures were visually checked for labels, clipping and units.

## Calibration packaging follow-up

The reference bandwidth CSVs are now preserved byte-for-byte in
`docs/audit_calibration/`, with original paths, byte lengths and SHA-256 hashes in its
README. Both the model and plotter resolve this versioned directory relative to their
script paths by default. `--calibration-dir` is an explicit override; `--results` now
selects comparison data only. Neither ignored `results/` calibration files nor the
scratch copy of the original model are needed to reproduce the analysis.

## Probed-list imbalance diagnostic

The CPU-only diagnostic in `docs/audit_probe_traffic.md` reconstructs selected list
lengths for all 10,000 queries, independently of GPU timing. At nprobe 64 its nominal
visited-vector excess over the uniform assumption is 6.13% on SIFT and 4.36% on DEEP.
This improves the streaming estimate only slightly; it does not explain the full
scan-kernel gap. `bandwidth_model.py --probe-traffic FILE.csv` optionally records the
proxy-adjusted payload/time/error columns alongside the unchanged uniform model.
These remain CPU-reconstructed traffic proxies, not GPU DRAM counter measurements.


## Audited defaults and explicit historical inputs

As of the completed audit, `budget_fit.load`, `bandwidth_model.py` and the plotter
default only to `results/audit_final/compare_<dataset>/`. If those inputs are absent,
they fail instead of silently falling back to the older November 25 comparison, old
root-level sweeps, or scratch results. The budget utility records `input_scope` in
its rows and output CSVs.

Historical comparisons remain readable only through an explicit directory argument,
for example `--comparison-dir results/compare_deep10m`. Such direct legacy input is
warned about and labeled `explicit_legacy_comparison_directory`; its data must not be
presented as the newly audited grid. Own-method diagnostics continue to use explicit
`results/audit_own_components/compare_<dataset>` paths.
