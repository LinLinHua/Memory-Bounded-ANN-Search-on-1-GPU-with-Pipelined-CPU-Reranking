# Correctness audit (He Sui, 2026-11-27)

## Findings and corrections

1. `logs/hs_correctness-14478188.out` is a failed historical run, not an all-pass certificate. SIFT1M and the sampled scan checks passed. DEEP10M's external ground-truth check reported five top-10 and two top-100 differences, plus an enormous relative distance error.
2. The neighbor comparator replaced a zero boundary by `1e-30`, then tested zero distances against this artificial nonzero boundary. This incorrectly rejected distinct IDs for identical zero-distance vectors. The corrected rule uses the actual boundary: absolute boundary difference and every symmetric-difference distance must be within `1e-4 * boundary`; for a zero boundary, that means exact zero. No absolute relaxation is applied to neighbor sets.
3. The distance check divided FP32 cancellation error by a near-zero denominator. The revised numerical policy is `abs(error) <= 1e-6 + 1e-4 * abs(float64_reference)` in squared-L2 units. The absolute allowance is explicit, configurable with `--distance-atol`, and appropriate to the unit-scale DEEP norm-subtraction cancellation observed in the old log (about `5.96e-7` at an exact zero). It does not change recall or neighbor-tie acceptance. Both absolute and positive-reference relative errors are reported.
4. The old component checks compared ranked distances but did not establish that each distance belonged to its returned ID. `bench_scan` now checks returned scan IDs against CPU-computed scores from the probed lists, and rejects missing/duplicate IDs. For reranking it checks ID validity, candidate membership, uniqueness, each ID's distance against CPU float64 recomputation, ordering/padding, and CPU/GPU set equivalence except for true boundary ties. These checks run outside all timed regions.
5. The validation job previously deleted generated ground truth and discarded successful component logs. It now retains generated `.ivecs`, Faiss IDs/distances (`.npz`), JSON summaries with every failed query, component CSVs/logs and provenance/source hashes in `results/correctness_<jobid>/`. Its walltime request is six minutes (historical full job: 96 seconds) with 16 GiB host RAM. No indexes or source data are overwritten.

## Verification performed locally

- `python scripts/test_check_correctness.py`: seven regression fixtures passed. They cover zero-distance duplicate vectors, a genuinely different near-zero neighbor, positive-distance ties, a missing interior neighbor, FP32 cancellation, a real numerical error, nonfinite distances and invalid/duplicate IDs.
- `bash -n scripts/check_correctness_a40.sbatch`: passed.
- The rerank validation block compiled as ordinary C++17 and passed seven fault-injection fixtures: true positive and zero ties pass; unrelated IDs with plausible distances, duplicate IDs, invalid IDs, false padding and tied IDs outside the candidates fail.
- Full CUDA compilation and dataset checks passed in A40 job 14993169, as recorded in `hs_audit_20261127.md`. Local fixtures alone were not used to certify dataset correctness.

## Dataset coverage of the GPU validation job

- Exact GPU brute force produces top-100 for all 10,000 queries on each dataset. Its independent CPU brute-force comparison checks the first 100 SIFT1M queries and first 20 DEEP10M queries.
- Faiss exact top-100 is compared against all 10,000 query rows in SIFT1M's published answers and our generated answers; for DEEP10M, against stored and newly generated answers. Top-10 and top-100 neighbor sets are checked, and the Faiss top-10 numerical distances are recomputed in CPU float64.
- Scan score/top-C checks cover the first 200 queries per setting, 8/4/1-bit, nprobe 16/64, C 100/1000, both fused and select top-C, on both datasets (48 configurations). CPU/GPU rerank checks cover all query rows in each configuration.
- The pipeline-versus-sequential equality check is outside this job because the end-to-end pipeline has not been integrated into the shared repository.

- Representative allocator tests additionally run 4-bit/nprobe64/C100 under floor(raw FP32 / 4) MiB on each dataset, require sampled search peak <= B, and require a 1 MiB allocation attempt to fail explicitly. This is not an exhaustive hard-cap proof for every library allocation or every configuration.

## Reproduce

```bash
mkdir -p logs
sbatch scripts/check_correctness_a40.sbatch
```

Check the exit status as well as the final `CORRECTNESS: ALL PASSED` line. Record the new job ID and JSON results before replacing the historical failure in a report. Keep the old log as an audit trail.

## Scope of memory and rerank validation

GPU-rerank validation allocates buffers before the own scanner's incremental-memory
baseline. Those validation-only buffers are excluded; scanner index, batch queries
and work buffers remain counted. `gpu_peak_mb` is sampled on one extra untimed warmed
search, using requested 100-microsecond sleeps with OS/interpreter-dependent cadence.
It can miss transient peaks and assumes exclusive use of the device by this job; it
is not an exhaustive allocator high-water mark or universal hard-cap certificate.

The CPU/GPU rerank check and the baseline CPU FP32 rerankers use separate code paths.
Agreement is numerical and tie-aware, not bit-for-bit identity or a single common
rerank routine. Candidate timing excludes all rerank and validation work.
