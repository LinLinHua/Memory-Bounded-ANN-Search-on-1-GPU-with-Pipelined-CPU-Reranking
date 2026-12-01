# He Sui task audit — 2026-11-27

Original shared source: `66064eba3cde2558a437d5656ecd08674fa1a87f`.
Original CSVs/logs and failed attempts are preserved. Detailed findings are in
`audit_correctness.md`, `audit_baselines.md`, `audit_budget_model.md`,
`audit_probe_traffic.md` and `report_claim_review.md`.

## 当前状态（给 He Sui）

- 数据准备、完整性检查、完整非流水线 A40 正确性验证均已通过；数据和 ground truth 没有被修改。
- baseline 的候选排序、传输计时、查询缓冲区显存计数、无效候选处理、进程隔离和失败传播缺陷已修正。
- **最终性能重跑已完成**：SIFT1M job **15006097** 成功，耗时 **12:36**；
  DEEP10M job **14998177** 成功，耗时 **26:43**，两者均为 exit `0:0`。
- **CPU 汇总 job15006098 成功**（约三秒），已校验并发布
  `/project2/prasanna_933/ANN-ac/results/audit_final/`：完整 **216 行**，每个数据集 **108 行**。
  source、allocation、输入文件、schema、网格完整性及必需证据均通过 curator 检查。
- 每个数据集的所有方法在同一 job、同一 A40、同 12 CPU 配额上运行。两份作业均在
  b11-09，但使用不同物理 A40 UUID；这是分别受控的数据集内比较，不冒称跨数据集同一块显卡。
- 预算、固定参数比较、模型和摘要数值产物已生成，见最终目录的 `analysis_summary.md`、
  `global_budget_winners.csv`、`fixed_parameter_comparison.csv`、`budget_*.csv` 及模型 CSV。
  模型与阶段和／理想重叠仍为估算，没有测到真实 pipeline。
- 服务器因缺少 Matplotlib 明确记录 `PLOTS SKIPPED`，数值分析仍成功。随后在本机用
  最终 curated 输入生成三组 PNG/PDF，图例／标题修正后**视觉 QA 已通过**；
  **Google 报告已同步核验表格、模型限制与负面结果**，读回内容已核对，原七张图片均保留。
- SIFT14998176 的失败、依赖它的汇总14998787 的取消、旧部分网格和环境修复证据均保留。
  最终选择只使用成功的15006097／14998177，不混入历史或失败作业的部分行。
- **Xinyi 的 pipeline、batch1/16 P50/P99 延迟、完整 OpenMP 扩展实验仍未整合**。
  原计划的独立 Faiss binary index 也未加入当前 runner；不能用 IVF-RaBitQ 代称已完成。

## Task record

| Task | Verified status / correction | Evidence / boundary |
|---|---|---|
| DEEP10M preparation | Passed; shapes/sizes/digests and finite data verified; no dataset changes | CPU jobs14992456 and14994465, retained integrity JSON/manifests |
| SIFT and GT structure | Passed; row dimensions, finite values, GT ID ranges and uniqueness checked | Same integrity evidence |
| Exact-search correctness | Passed after zero-boundary and FP32 tolerance corrections | A40 job14993169; full 10,000-query Faiss top10/top100 comparisons per dataset |
| Scan/top-C/rerank correctness | Passed with ID-to-distance, membership, uniqueness, order and padding checks | Same A40 job; 48 component configurations and retained CSVs/logs |
| Representative budget enforcement | Passed for tested own-scanner allocations; not an exhaustive cap proof | Job14993169; SIFT B122 MiB/peak84 and DEEP B915 MiB/peak518; both reject 1 MiB |
| Baseline implementation/build | Corrected and verified | Build/CPU job14993159; helper regressions; five real nested-activation import checks; successful full replays |
| Baseline performance grid | **Complete: 216 curated rows** | SIFT15006097, DEEP14998177; 108 rows/dataset; post15006098 and `manifest.json` |
| Budget comparison | Numerical output complete at recall targets0.90/0.95/0.99 using common batch128, actual recalls and sampled peaks | `budget_*.csv`, `global_budget_winners.csv`, final analysis summary; finite tested scope only |
| Bandwidth model | Corrected numerical analysis complete; estimates remain labeled | `model_*.csv`, `bandwidth_model.csv`, `model_choices_*.csv`, versioned calibration inputs |
| Probed-list traffic diagnostic | Complete; list imbalance explains only part of the model error | CPU job14996663, proxy CSVs/manifests and probe regression tests |
| Reproduction and evidence selection | Module/PATH setup, isolated output, failures and strict curation tested; real performance/postprocessing completed | Six-job future submission workflow; actual jobs and self-contained final provenance |
| Figures/report | Three final PNG/PDF sets passed visual QA; Google report synchronized with verified audit tables and checked by read-back | `results/audit_final/figures/`, final report export/screenshot; server plot-skip history retained |
| Pipeline/latency/scaling | **Not integrated; Xinyi pending** | Outside this HS audit; no measured pipeline QPS or equality claim |

## Correctness coverage and numerical policy

10M × 96 × FP32 is 3,840,000,000 bytes = 3.84 decimal GB = 3,662.109375 MiB =
3.576278687 GiB, not 3.66 GB. SIFT1M's raw payload is 512 decimal MB = 488.28125 MiB.
The `*_mb` benchmark columns are MiB; bandwidth is decimal GB/s. Captions and
historical bitmap labels require this distinction.

Faiss exact top-10/top-100 sets were checked for all 10,000 queries per dataset.
SIFT published-vs-Faiss top-10: 9,942 identical, 58 true boundary ties, zero genuine
differences. DEEP stored-vs-Faiss top-10: 9,991 identical, nine boundary ties;
top-100: 9,988 identical, twelve ties; zero genuine differences in both. Newly
produced GPU brute-force answers pass the full-query Faiss comparisons too.
Independent CPU brute-force checks cover the first 100 SIFT / 20 DEEP queries.

Numerical distance checks use
`abs(error) <= 1e-6 + 1e-4*abs(float64_reference)` in squared-L2 units. DEEP maximum
absolute error was about 1.04e-6; maximum error divided by its allowed tolerance was
0.733. Maximum positive-reference relative error alone was 2.81e-3, so universal
pure-relative 1e-4 agreement would be false. Neighbor sets retain a separate relative
1e-4 boundary-tie rule; an exact zero boundary admits only exact zero distances.
The numerical absolute allowance never converts a wrong neighbor into a tie.

Component coverage is 8/4/1 bits × nprobe16/64 × C100/1000 × fused/select × two
datasets = 48 configurations. Scan/top-C checks cover the first 200 queries per
configuration; CPU/GPU rerank checks cover all query rows. Returned IDs and their
associated distances are checked. Pipeline equality is outside this coverage.

## Final performance evidence and scope

`results/audit_final/manifest.json` selects exactly these successful dataset runs:

| Dataset / step | Job | Actual duration | Result |
|---|---:|---:|---|
| SIFT1M complete retry | 15006097 | 12:36 | Completed, exit0:0; 108 configurations |
| DEEP10M complete run | 14998177 | 26:43 | Completed, exit0:0; 108 configurations |
| CPU curation/analysis | 15006098 | About3 seconds | Completed; full grid/evidence checks and numerical analysis |

Both GPU runs used b11-09, 12 CPUs, batch128, all10,000 query rows, one warm-up and
five measured candidate-search repetitions. SIFT's A40 UUID is
`GPU-3a067b83-9e6b-0685-b881-eec11a9b16c2`; DEEP's is
`GPU-d2a0859f-b0bf-8def-7a88-f2767adf07cb`. Each dataset's methods share its own
allocated GPU. Cross-dataset performance is not an isolated same-physical-GPU scaling test.

Each dataset has 32 own-method rows, 36 Faiss rows, 32 Python cuVS rows and eight
1-bit RaBitQ rows. The finite grid uses nprobe16/32/64/128 and C100/1000;
Faiss SQ/Flat use C100, and Faiss PQ also uses C1000. Own configurations and
cuVS/RaBitQ parameter pairs run in fresh processes; Faiss uses one fresh process
per encoding/C with increasing nprobe. Source hashes, environment locks, GPU/CPU
allocation, original CSVs and actual recalls remain available in final provenance.

Numerical results and figure input-point CSVs are the reproducible sources for
report updates. Original Table3/Fig7 values are historical and must not be relabeled
as this corrected comparison. Code payload ratios are distinct from total sampled
GPU footprint, and a common recall target does not mean identical measured recall.

## Preserved failed/interrupted attempts

- Job14992832 was deliberately stopped after producing its complete own-method and
  Faiss C100 subsets. Its grouped cuVS rows are process-history diagnostics, not
  independent-configuration memory measurements. It is excluded from the final216.
- SIFT14998176 failed at nested cuVS-to-Faiss activation after its own/Faiss C100 stages.
  Those partial rows remain diagnostic only. Dependent postprocessing14998787 was
  cancelled; neither is certified as successful.
- The final retry15006097 and post15006098 replace those failed/cancelled stages.
  Selection notes and original logs remain preserved rather than overwritten.

### Nested activation repair and provenance

CARC's conda module reload put base Python ahead of the activated environment in
PATH even though `CONDA_PREFIX` named Faiss. The shell-only repair prepends the
target environment's `bin`, runs `hash -r`, and verifies Python's resolved prefix.
Five real imports/prefix checks passed for cuVS -> (Faiss subshell) -> parent cuVS
-> direct Faiss -> direct cuVS. They used one CPU and no GPU search; the later
successful full runs establish the actual benchmark replay success.

For DEEP14998177 the repair was atomically deployed at **2026-11-28 04:46:30 UTC**
(2026-11-27 20:46:30 PST), before its isolated helper stage. Original main provenance
is unchanged. `provenance/deep10m/activation_hotfix/`, `selection_note.txt`, and the
source supplement retain the old file, diff, phase log, real nested-import proof
and effective source hashes. SIFT15006097 started with the fixed environment code.
Benchmark computational source and timed algorithms were unchanged by this repair.

Old `baseline_env.sh` SHA-256:
`e835fe9db7f43453cf062b0324824970794f073471aec0f991ada90b9dc0dd81`.
Fixed SHA-256:
`ce0fa0a67dd641c7e6cee7f518096b74108e38f6895f44e78e19b489cb1e90c3`.

## Budget/model interpretation and plots

The final numerical analysis has been generated from the curated216, including
fixed-parameter comparisons, best tested configurations under each budget, and
model-vs-measurement choices. Report actual recalls and preserve negative results;
no global optimum, mandatory crossover or superiority over all ANN algorithms follows.

The prior own-only subset remains in `results/audit_own_components/` as an explicit
historical diagnostic. It is not a competing final library comparison. CPU
job14996663 independently reconstructed coarse probes in float64 for all10,000
queries: the np64 visited-vector proxy is 1.06133 times uniform on SIFT and1.04360
on DEEP. That diagnostic explains only a small part of the model gap, is not a
GPU DRAM counter, and may differ at FP32 probe boundaries. Final model files label
nominal payload traffic and component-sum/ideal-overlap estimates accordingly.

Post15006098 recorded `plots=skipped: Matplotlib unavailable in existing Faiss environment`
and exit0 for its required numerical work. Three plot sets were subsequently
produced locally from the final inputs: `recall_qps`, `budget_qps` and
`stage_estimates`, each PNG/PDF. All three passed separate visual QA after caption
and legend corrections; they are not certified merely by the server's numerical exit
status. The Google report now includes the verified SIFT/DEEP tables, source jobs,
model limits and counterexample, and its final read-back export was checked. The
original seven images remain preserved; historical bitmap captions identify their
scope. Final evidence includes `google-final-results.jpg`.

### Main findings from the final CSVs

- At Recall@10 >= 0.95 on SIFT, the best tested configuration changes across sampled
  budgets: at raw/8, 1-bit fused np64/C100 gives 60,638 candidate QPS at 0.95923 recall
  and 46 MiB peak; at raw/4 and raw/2, 4-bit fused np32/C100 gives 130,405 QPS at
  0.97863 recall and 78 MiB. This is a finite-grid configuration change, not a
  precise continuous crossover budget.
- On DEEP at the 0.95 target, 1-bit fused np32/C1000 gives 86,258 candidate QPS,
  only about 0.76% above 4-bit fused np32/C100 (85,604). Their CPU rerank components
  are 77.856 versus 10.196 ms. The small candidate median difference has no confidence
  interval here and does not establish an end-to-end win or measured overlap benefit.
- The higher-recall counterexample must remain: on DEEP at target 0.99 and raw/4 or
  raw/2, cuVS PQ d/4 np128/C100 gives 27,468 QPS, recall 0.99186 and 792 MiB peak,
  versus the best tested own setting, 1-bit fused np128/C1000, at 25,542 QPS,
  recall 0.99201 and 378 MiB. cuVS has about 7.54% higher median candidate throughput
  while using about 2.10x sampled memory. Same-family SQ/RaBitQ speedups do not imply
  a win over all PQ configurations; these five-run median comparisons have no
  confidence intervals.

Sources: `global_budget_winners.csv`, `fixed_parameter_comparison.csv`,
`compare_deep10m/ours_b128.csv` and `analysis_summary.md` within
`results/audit_final/`. Component-sum and ideal-overlap rates remain estimates.
The synchronized report is [EE451 ANN Final Report](https://docs.google.com/document/d/1c0hgiz4XD2yDa8OuQ_wCwCOAx3ZG_79KqPbW2r-Vgnc/edit).

## Reproduce without duplicating the completed audit

The current audit is complete numerically; no recovery submission or duplicate
performance run is required. Review `manifest.json`, `analysis_summary.md`, and
`postprocess_provenance_15006098.txt` in the final directory. To regenerate its
CPU summaries, use:

```bash
bash scripts/summarize_hs_audit.sh results/audit_final
# In an environment with Matplotlib:
bash scripts/summarize_hs_audit.sh results/audit_final --plots
```

For a new independent replay from the shared project root with the existing data,
indexes and environments:

```bash
bash scripts/reproduce_hs_audit.sh
```

This submits six fresh dependent jobs: data, build/import regressions, correctness,
complete SIFT, complete DEEP, and CPU curation/analysis after both GPU jobs succeed.
It prints unique IDs/output paths. Output guards refuse existing artifacts; future
postprocessing publishes only validated grids and records optional plot status.
The workflow does not automatically rewrite Google Docs or this audit record.

## Remaining scientific limits

- A common minimum recall target does not mean exactly equal actual recall; the
  independently trained coarse partitions differ. Preserve actual recall per row.
- Half the compressed code payload need not mean exactly half total peak GPU memory.
- Sampled 0.1 ms peaks may miss shorter transients. Representative allocator tests
  supplement budget plots but are not an exhaustive hidden-allocation hard-cap proof.
- Calibration from an older synthetic SIFT CPU microbenchmark may not transfer to
  real candidates, another dataset, CPU, NUMA placement or allocation. Cache/selection
  and metadata are omitted from the simple streaming model.
- The final finite grid includes SQ/PQ/Flat/RaBitQ and our methods. CAGRA and cuVS
  CPU refinement are not implemented; no superiority over all ANN families or
  untested settings is established.
- Measured pipeline QPS, sequential/pipeline equality, batch1/16 P50/P99 latency and
  full OpenMP scaling remain incomplete project tasks outside this HS audit.
