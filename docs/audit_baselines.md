# HS baseline audit (2026-11-27)

Source audited: shared CARC checkout at `66064eb`, copied before changes. Historical
CSV/log files are preserved. Replays must use a new output directory because timing,
memory and CSV schemas changed. GPU replay results belong in the main audit record;
this file records the implementation review and CPU regression checks.

## Findings and corrections

1. **The legacy cuVS launcher could not run against the current source.**
   `cuvs_baseline_a40.sbatch` passed removed `--refine`, `ivf_sq` and `cagra` options.
   It now requests only supported IVF-Flat/PQ variants and sets EAGER CUDA loading.
   The old failed `pq_dim` log came from an older scratch copy; that implementation
   is not the current shared source. No SQ, CAGRA or host-refine coverage is claimed
   for the current cuVS Python runner.

2. **RaBitQ's unrefined recall used unordered candidates.**
   The first ten elements of a top-C set need not be the approximate top ten.
   The old C=1000 `recall10_no_rerank` figures (e.g. 0.01652) are not valid measures
   of unrefined quality. The corrected code downloads estimated distances and
   sorts outside the timing region before computing that column. Python cuVS
   also sorts its output explicitly before the same quality measurement.
   Historical reranked recall evaluates the entire set and was not affected by
   the unordered-output defect.

3. **RaBitQ timed only ID download, contrary to the stated contract.**
   It now downloads both candidate IDs and estimated distances, matching the
   host-to-host comparison contract. New timing results supersede old QPS;
   CPU sorting and exact reranking remain outside the timer.

4. **RaBitQ excluded its resident query buffer from device memory.**
   The baseline is now the context/handle/cuBLAS reading before the query buffer
   allocation (with an explicit adjustment for the separate warm-up ablation).
   Query, index, outputs and search workspace count toward the reported peak.
   Python cuVS likewise uses the context/handle/cuBLAS baseline, frees the
   temporary full-vector construction input before search, and counts resident
   query buffers. It does not keep an unnecessary device query copy when
   transfers are timed.

5. **Python reranking could crash or silently repeat a result with missing slots.**
   All three rerankers now reject negative/out-of-range sentinel IDs, deduplicate
   candidates and pad missing answers with -1. Python uses deterministic ID
   order for exact distance ties; raw ID recall can still differ from a
   tie-aware correctness judgment on duplicate vectors.

6. **Result provenance was incomplete.**
   New CSV rows label `transfer`, `timing_version`, and `memory_version`; RaBitQ
   also labels `warmup`. Corrected timed rows use `host_to_host_v2` and
   `context_cublas_v2`. Faiss refuses appending a different schema to an existing
   CSV rather than corrupting its columns. Use fresh CSVs for C++/cuVS replays too.

## Validation

- Python syntax compilation passed for both Python baselines.
- `bash -n scripts/cuvs_baseline_a40.sbatch` passed.
- `scripts/check_baseline_helpers.py` passed using the actual source helpers:
  Python sentinel/duplicate/missing-candidate cases and a C++ unordered top-C
  case that would give the wrong unrefined top ten before the correction.
- Full Faiss/cuVS imports, CUDA compilation, allocation measurements and speed
  require an A40 Slurm replay; CPU tests do not establish those results.

Recommended bounded replay: both datasets, batch 128, five measured repetitions
following a warm-up, nprobe 16/32/64/128. Faiss GPU SQ4/SQ8 uses C=100 (its current
GPU SQ implementation rejects k>512); cuVS RaBitQ uses bits=1, C=100/1000,
`--transfer 1 --warmup 0`. Compile RaBitQ with `scripts/build_cuvs_rabitq.sh`.
Use the same query set and record actual post-rerank recall per row.

## Limits of the comparison

The final report compares SQ4/SQ8 and RaBitQ, with IVF-Flat as reference.
Those results do not establish superiority over IVF-PQ, CAGRA, a tuned graph
index or all ANN libraries. Some of these were included in the proposal but
are outside the final report's narrower comparison. Exact-recall matching
requires tuning and reporting actual recall, not merely using the same nprobe.
The timing region excludes exact rerank; it is not end-to-end pipeline QPS.
Peak memory is sampled during an additional untimed warmed search, with a requested
100-microsecond sleep rather than a guaranteed sampling period. It can miss brief or
nonrepeated peaks and assumes no other process uses the device.

## Comparison runner failure handling

The legacy `ll_compare_a40.sbatch` could return success after an intermediate
method failed. Bash disables `errexit` inside a subshell placed on the left of
`||`, and Faiss explicitly swallowed failures with `|| echo`. Each method now
runs in an errexit-enabled standalone subshell; the parent collects its exit
status afterward and continues other methods. Faiss still tries its sibling
algorithms but returns nonzero if any failed. `check_runner_failures.py` ran the
actual runner against temporary command stubs: success and one injected failure
in each of ours/cuVS/RaBitQ/Faiss all produced the expected job status, and later
methods/sibling Faiss algorithms were still attempted.

## Standalone replay isolation and environment setup

Standalone launchers now stop if their module/conda initialization fails.
RaBitQ explicitly sources `module_init.sh` before its direct module commands,
which is needed when submitted from a non-login SSH shell. Existing command-line
arguments are still forwarded to the same underlying programs.

Default output roots are per job and never overwrite the archived final results:

| Launcher | Default output root |
| --- | --- |
| `faiss_baseline_a40.sbatch` | `results/hs_faiss_<jobid>/` |
| `cuvs_baseline_a40.sbatch` | `results/hs_cuvs_<jobid>/` |
| `cuvs_rabitq_a40.sbatch` | `results/hs_rabitq_<jobid>/` |
| `ll_compare_a40.sbatch` | `results/ll_compare_<jobid>/compare_<dataset>/` |

`RUN_DIR` overrides the run root; `RESULT_DIR` is an alias when `RUN_DIR` is
unset. Existing target CSVs are rejected, so a repeat/requeue must choose a
fresh output directory. The comparison runner adds `compare_<dataset>` below
the chosen run root. `CSV_TAG` remains supported by the HS Python launchers.

`check_launcher_outputs.py` passed nine stubbed replay cases (three launchers
with default output, RUN_DIR and RESULT_DIR): failed environment setup returned
nonzero, successful output went to the expected directory, and a second run
refused to change existing CSVs. `check_runner_failures.py` passed seven cases,
including both output overrides and failure injection in every method. All
four launcher scripts passed `bash -n`.

## Fresh-process cuVS memory replay

A multi-algorithm cuVS process can retain RAFT/cuVS workspaces after its index
is destroyed. Freeing the CuPy pool and deleting the index do not establish
that those library-owned allocations have been released. Subtracting a fixed
context baseline then charges previous methods' retained state to later ones.
Likewise a later parameter row can inherit an earlier search's workspace.
Grouped runs remain useful process-history diagnostics, but should not be used
to claim the minimum device memory of each independent configuration.

`audit_cuvs_isolated_a40.sbatch` avoids this by default: every dataset/algorithm/
nprobe/C tuple gets a fresh process, including 1-bit quant4 RaBitQ. It rebuilds
the RaBitQ executable on the assigned compute node, preserving `-march=native`
portability. Its scope is SIFT1M and DEEP10M, batch 128, nprobe 16/32/64/128,
C 100/1000, one warm-up plus five timed repetitions. The script records source
and binary hashes, exact commands, GPU identity, package versions and the conda
explicit package list. CSV prefixes are accepted by the budget loader.
`ISOLATE_CONFIGS=0` is a faster Python per-algorithm diagnostic mode; it does not
provide strict per-parameter isolation. RaBitQ remains per-parameter isolated.
The strict-mode stub regression passed with 24 distinct processes and CSVs for
a reduced two-algorithm/one-dataset case; actual GPU results remain required.

The isolated replay also supplements the main Faiss C=100 grid with C=1000
for GPU IVF-PQ at d/2, d/4 and d/8 bytes per vector. Each PQ index type gets a
fresh process with nprobe 16/32/64/128, batch 128 and five measured repetitions.
Its rows append to a new `faiss_pq_C1000_b128.csv` per dataset; this is supported
for PQ and does not bypass the separate Faiss GPU scalar-quantizer k<=512 limit.
Faiss activation runs in a subshell so subsequent cuVS processes use the correct
environment. Package versions, environment lock and commands are recorded too.
The helper time limit is 30 minutes. `SKIP_FAISS=1` is available for diagnostics;
the default includes the supplement. The updated reduced-case regression passed
with 24 strict cuVS/RaBitQ invocations plus three Faiss PQ invocations.

## Complete per-dataset jobs

For scheduling, the complete audited grid can run as one job per dataset on
any A40. Each dataset's ours/Faiss/cuVS/RaBitQ measurements then share the same
node, GPU and 12-CPU allocation. `DATASETS=sift` or `DATASETS=deep10m` selects
one dataset; `DATASET` is a singular alias, and the canonical selection is
exported to the isolated child runner. Main and helper provenance record the
selection, OpenMP thread count, Slurm CPU allocation, CUDA-visible devices,
Slurm node list, hostname and GPU UUID. Both launchers default to 12 CPUs and
16 GiB; submit with the chosen per-dataset Slurm time limit.

`check_audit_job_scope.py` passed the complete shell flow with stubs: singular
and plural dataset selection, expected process counts (32 ours, 9 Faiss,
32 Python cuVS and 8 RaBitQ), uniform 12-thread settings, existing-output refusal,
and fail-closed behavior when each of the four methods was forced to fail.
These process counts correspond to 108 configuration rows per dataset because
each of the nine Faiss processes emits four nprobe rows.

## Fairness scope of the corrected candidate comparison

The common task is host queries to host candidate IDs and FP32 estimates, excluding
index build, exact reranking and validation. It is not a common implementation: ours
stages pageable inputs and caller outputs inside timing; Python cuVS/RaBitQ prepare
pinned queries beforehand; Faiss stages host arrays internally. Ours reuses buffers,
while baseline timing includes API allocation and Python concatenation. Ours returns
32-bit IDs versus Faiss/RaBitQ's 64-bit API IDs, so output byte counts differ.

Incremental memory counts each implementation's resident search buffers, including
RaBitQ's full-query device buffer versus ours' batch-sized buffer. It subtracts each
process's runtime baseline; ours also excludes preallocated GPU-rerank validation
buffers. Retained handles/library state differ, so this is not an identical fixed
context deduction or the whole-process high-water mark. Exact CPU FP32 reranking
uses separate implementations and tie policies, and remains outside candidate QPS.
See `measurement.md` for the sampled-peak limitation and per-dataset allocation scope.

## Dependent CPU postprocessing

`reproduce_hs_audit.sh` submits one shared data/build/correctness dependency chain,
then complete SIFT and DEEP jobs independently (12 CPUs each), then one CPU
postprocessing job with `afterok:<SIFT>:<DEEP>`. Every replay has a new output root;
inherited run/dataset overrides are cleared inside the submission script.
The printed curator command documents exactly which two complete jobs will be used.

`audit_postprocess.sbatch` requires `SIFT_RUN`, `DEEP_RUN`, and a new `OUTPUT`.
It refuses existing results, checks the full grid/provenance, and propagates
curation/analysis failures. It records source/calibration hashes, input paths,
Python/Matplotlib versions and exit status. It activates the existing Faiss
Python environment without changing shared packages. If Matplotlib is absent,
required analysis still runs and both the log and provenance explicitly say
`PLOTS SKIPPED`; that status must not be described as completed plotting.
A curated result can later be plotted using `summarize_hs_audit.sh RUN --plots`
in an environment where Matplotlib is available.

The workflow regression uses temporary Slurm/Python stubs: each submission
failure stops further submissions, both dataset jobs depend on the shared
correctness job, and postprocessing depends on both dataset jobs. It also
checks missing/existing output guards, environment/curation/summary failures,
optional-plot status and explicit export of the two input runs and new output.

## Nested conda activation repair

SIFT job 14998176 exposed an environment defect when the strict helper switched
from cuVS to Faiss: CARC's conda module reload put the base environment's `bin`
ahead of the requested environment's `bin`. `CONDA_PREFIX` correctly named
Faiss, but `python` resolved to the base interpreter and could not import Faiss.
A repeated `conda activate` or `hash -r` alone did not repair that PATH order.

`baseline_env.sh` now prepends the activated `CONDA_PREFIX/bin`, resets Bash's
command cache, and verifies `realpath(sys.prefix) == realpath(CONDA_PREFIX)`.
The fix changes shell environment selection only; benchmark source and timed
regions are unchanged. A separate staged proof on discovery2 passed real
cuVS/Faiss imports for cuVS -> (Faiss subshell) -> parent cuVS -> direct Faiss
-> direct cuVS, using the actual fixed script and symbolic links to the real
CARC environments. Fixed script SHA-256:
`ce0fa0a67dd641c7e6cee7f518096b74108e38f6895f44e78e19b489cb1e90c3`.
Proof: `activation-proof-20261127/nested-activation-proof.log` in the audit
workspace. It used one OpenMP/OpenBLAS/MKL thread and no GPU search; an initial
unbounded login-node import hit the OpenBLAS 64-thread resource limit, so that
failed diagnostic is not treated as a successful validation. The build gate
now includes a real nested-activation fixture instead of relying only on
stubbed runner tests. Original failed job output must remain preserved.


## Completed final replay

SIFT15006097 completed in12:36 and DEEP14998177 in26:43, both exit0:0 on b11-09.
Each used one A40 and12 CPUs uniformly across its methods; physical GPU UUIDs
are different between datasets and are retained in the manifest. CPU post15006098
completed numerical curation/analysis, verifying216 rows (108/dataset):32 own,
36 Faiss,32 Python cuVS and8 RaBitQ per dataset. Final artifacts are in
`results/audit_final/`; partial/failed SIFT14998176 and cancelled post14998787 remain
excluded history. The DEEP activation repair before helper startup and SIFT retry's
fixed startup are reconstructible from preserved hotfix/source-supplement evidence.

The server's postprocessing explicitly skipped plots because Matplotlib was absent.
Three PNG/PDF sets were later generated locally from final inputs and passed
separate visual QA after caption/legend fixes. The Google report is synchronized
with the verified audit tables, job sources, model limits and PQ counterexample;
its read-back export was checked and all seven original images retained. These
later checks are distinct from the server's numerical completion and plot skip.
No pipeline, batch1/16 latency, thread-scaling or standalone Faiss binary-index
completion is claimed by these216 rows.
