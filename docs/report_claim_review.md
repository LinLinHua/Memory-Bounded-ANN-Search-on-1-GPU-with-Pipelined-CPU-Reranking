# Independent review of report claims and final audit record template

This review separates the original report's scientific claims from the numerical
results that must be drawn from the final coherent audit. It does not promote any
partial, old, mixed-process or mixed-CPU result to the final comparison.

## Claims requiring a correction or qualifier

| Original claim / location | Required treatment in the updated report |
|---|---|
| DEEP10M FP32 size is 3.66 GB | Correct to 3.84 decimal GB = 3,662.109375 MiB = 3.576278687 GiB. A number rounded to 3.66 is thousands of MiB, not GB or GiB. Fix table/figure captions as well as prose; preserve historical bitmap only with an explicit correction. |
| 4-bit reaches the same recall with half GPU memory | State half the compressed code payload (48 versus 96 bytes/vector for DEEP). Full sampled peak includes IDs, metadata and workspace, so it need not be exactly one half. List actual recall and sampled peaks. |
| Every scan is memory-bound; only fewer bytes/wider loads can improve it | Restrict the bandwidth-bound observation to the profiled initial kernels. Fused selection, especially at 1 bit, can dominate even with low device-bandwidth use. A simplified byte model is not a full roofline diagnosis. |
| Hypothesis 4: specialization beats a general library | Fixed SQ/RaBitQ speed ratios only support those pairs at their stated parameters and actual recalls. Use the new PQ budget results to discuss the broader hypothesis, including negative results. Do not claim superiority over CAGRA, all ANN methods, untested parameters or CPU refinement. |
| Table 3 / Fig. 7 calls recalls matched | Display actual Recall@10 for each row. Common target >=0.95 is a common quality constraint, not exactly identical measured recall. Same nprobe does not guarantee the same recall because coarse lists differ. |
| Old 3.4x RaBitQ advantage and GPU peaks | Replace with final replay values after corrected ID+distance transfer and memory accounting. Do not carry the old ratio into the new protocol. Compare the intended 1-bit quant4 mode, at the same C and explicitly stated actual recall. |
| Old C=1000 unrefined RaBitQ recall | Invalid because unsorted top-C candidates were interpreted as the first ten. Preserve only as a diagnosed historical result; use sorted corrected approximate distances for a new unrefined quality claim. Entire-candidate reranked recall was unaffected by ordering. |
| CPU rerank takes 7–9 / 66 ms | Replace with the final coherent per-dataset job's measured stages and CPU allocation. These values depend on the dataset, C, CPU conditions and allocation. Do not mix old 16-core, intermediate 12/16-core or partial-job stage timings. |
| Pipeline diagram or `max(Tscan,Trerank)` proves overlap/QPS | Treat the diagram as intended architecture until the pipeline exists and is tested. Stage sums and maxima are estimates; fill/drain, synchronization and resource interference are absent. Do not label them measured end-to-end or measured pipeline throughput. |
| All distances agree to pure relative 1e-4 | Correct to the audited numerical policy: absolute error <=1e-6 +1e-4*abs(float64 reference). Report the positive-reference maximum relative error as well. The separate neighbor-boundary tie test is not relaxed by the absolute allowance. |
| All checks passed | Scope it to the completed audit job: all-query external exact-set checks; CPU reference subset; sampled scan/top-C checks; full rerank ID/distance checks; representative allocator tests. No pipeline correctness claim is implied. Retain the old failed log. |
| No configuration fits B, therefore the budget is impossible | State no configuration in the tested grid/families satisfied both measured peak and quality target. Budget curves filter sampled peaks; they are not an exhaustive hard-cap proof or proof over every possible index. |
| List imbalance explains the simple bandwidth-model gap | The CPU reconstruction found only 6.13%/4.36% extra visits at nprobe64 on SIFT/DEEP. Correcting for that proxy leaves most of the 8-bit and 1-bit gap. Preserve this negative diagnostic rather than fitting the explanation to the hypothesis. |
| 3.8x optimization chain / rotation ablation as part of new audit | The existing chain/rotation studies can remain as historical LL ablations, with their own sources, timing version, node/allocation and actual recall. This HS replay does not automatically rerun or certify all historical Nsight/optimization figures. |

## Final evidence acceptance checklist

Before writing final benchmark numbers, check all of the following against the
curated manifest, source CSVs and job provenance:

- Two coherent, successful per-dataset jobs, all four method families within each
  dataset sharing that job's A40 GPU/node, 12 allocated CPU threads and environment.
  It is acceptable for the two datasets to use different A40 nodes; cross-dataset
  CPU-stage changes must not be treated as an isolated workload-scaling experiment.
- Expected grid is 108 rows/dataset: 32 own-method rows, 36 Faiss rows, 32 Python
  cuVS rows and eight 1-bit RaBitQ rows. All query counts are 10,000; batch is 128;
  nprobe is 16/32/64/128; C is 100/1000 where supported. Faiss SQ/Flat uses C100.
- Final curation contains only those jobs. Failed/interrupted runs, old final-table
  files and grouped cuVS memory-history diagnostics are not included.
- Baseline CSVs use corrected timing/memory provenance, timed transfers enabled,
  and no timed exact rerank. All QPS agrees with 10,000/elapsed candidate time.
- Sampled GPU peaks are finite/positive. They use the documented common runtime
  baseline and per-configuration cuVS/RaBitQ isolation. Own workspaces are sized for
  one configuration. Memory is MiB; bandwidth is decimal GB/s.
- New functions never fall back to old results: default input is only
  `results/audit_final/compare_<dataset>`. Missing curated data causes failure.
- Final fixed-parameter table contains actual recall, C, QPS, peak and both source
  paths. Budget winners are selected among all included SQ/PQ/RaBitQ/Flat/own rows
  satisfying a common target, with unachievable tested targets explicitly marked.
- Model calibrations are versioned in `docs/audit_calibration/`, with source hashes.
  CPU probe-traffic diagnostics remain labeled CPU reconstructions, not GPU counters.
- Plot data and source paths are saved with the plots. Candidate measurements and
  stage-based estimates use distinct line styles and labels. No missing fit is drawn
  as a zero-throughput measurement.

## Template for the final audit record

Fill this from the completed jobs and `results/audit_final/analysis_summary.md`.
Do not fill it using a partial job merely to avoid an empty field.

- Audited source base and applied change digest: [source revision / patch manifest].
- Data integrity evidence: job14992456 and `results/audit/data_integrity.json`.
- Correctness evidence: completed A40 job14993169, full JSONs and retained component logs.
- Coherent SIFT performance job: 14998176, [final state/node/GPU UUID/CPU allocation].
- Coherent DEEP performance job: 14998177, [final state/node/GPU UUID/CPU allocation].
- Final curation manifest and source counts: [path/hash; 108+108 verified rows].
- Fixed nprobe64 comparison: [generated table; actual recalls and peaks; new ratios].
- Budget results at targets .90/.95/.99: [generated winners and explicit tested-grid gaps].
- Main model conclusion: [agreement/disagreement in chosen compression at each budget,
  errors versus separate measured stages, calibrated-rate assumptions].
- Probed-list diagnostic: job14996663; 1.06133/1.04360 traffic multipliers at nprobe64;
  remaining 8-bit ratios 1.810/1.548 in the earlier own-method diagnostic. If using
  final coherent stage timings, regenerate these error ratios with those times.
- Reproduction command and requirements: [successful CPU tests; source/environment locks;
  exact final postprocessing invocation; figure paths].
- Items still assigned outside HS scope: integrated pipeline and its sequential-equality
  check, measured end-to-end QPS, batch1/16 P50/P99 latency, CPU thread scaling, optional
  GIST/dynamic batching/LLM KV retrieval and binary tensor-core experiments.

## Report-ready limitation paragraph

The comparison covers a finite parameter grid on two datasets, with one A40 per
per-dataset job. Reported search throughput ends when candidate IDs and approximate
distances reach host memory and excludes exact CPU reranking. Actual recall differs
slightly between independently trained coarse indexes, so budget comparisons use
common minimum recall targets and report the achieved values. Memory feasibility is
based on sampled search peaks above the documented runtime baseline; very short
transients can be missed. Stage-sum and ideal-overlap throughput are estimates from
separately measured components, not an implemented pipeline measurement. The simple
bandwidth model omits selection, metadata, cache behavior and launch/copy overhead;
CPU-reconstructed list traffic is a diagnostic proxy rather than GPU DRAM counters.
The results do not establish optimality over all ANN methods or untested settings.

## Portable model check performed during this review

A temporary fresh copy containing only `scripts/{budget_fit,bandwidth_model,
plot_audit_analysis}.py` and `docs/audit_calibration/` was run from `/tmp`, with
`--results` pointing to an absent directory and explicit own-method diagnostic input.
The model and optional probe proxy completed successfully without any results-directory
calibration files. Both copied calibration files matched their recorded SHA-256 hashes.
All six budget/model regression tests passed again. This checks resource lookup and
measurement-boundary handling; it does not replace the pending coherent GPU replays.
