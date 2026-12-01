# Data, candidate and result interfaces

Audited against the C++ headers and the 2026-11-27 validation run.

## Files and IDs

- SIFT `.fvecs`: each row is little-endian int32 dimension followed by that many FP32 values.
  `.ivecs` uses the same row header with int32 values instead of floats.
- DEEP `.fbin` / `.ibin`: two little-endian int32 values `(rows, dimensions)`, followed by
  row-major FP32 / int32 payload. DEEP10M is the first 10,000,000 base rows in original
  order, without normalization or shuffling. Its public queries are 10,000 × 96.
- Every neighbor ID is a zero-based original base-row ID, never an IVF storage position.
  DEEP1B's full-billion ground truth cannot replace this prefix's exact ground truth.
- Published SIFT and generated DEEP ground-truth files hold top-100 IDs per query.
  The reported quality metric evaluates the first ten IDs.

## GPU candidate stage

`IvfScanner::search(queries, nq, nprobe, C, cand_ids, cand_dist)` takes host FP32 queries
of shape `nq × d`, and writes host arrays of shape `nq × C`: int32 original IDs and FP32
estimated squared-L2 scores, sorted by increasing score. Missing slots use `-1` and
positive infinity. Candidate IDs must be distinct within a row. Boundary ties can be
resolved with different IDs; scores must still belong to the returned IDs.

The scanner preallocates for its configured maximum batch, nprobe and C. To compare
minimum tested search footprints, the audit starts a fresh process/scanner for each
own-method configuration. Batch size controls calls to the scanner; it does not by
itself implement overlap with CPU reranking.

## Exact rerank

`RerankArgs` holds host `base[n × d]`, `queries[nq × d]`, `cand[nq × C]`, dimensions,
query/candidate counts, k and prefetch distance. Its candidate precondition is distinct
IDs in `[0, n)`, with `-1` padding. The low-level API has no n field and does not validate
arbitrary out-of-range positive IDs; callers must satisfy this precondition. The baseline
wrappers additionally filter invalid candidates and deduplicate them.

CPU/GPU outputs are int32 IDs and FP32 exact squared-L2 distances of shape `nq × k`,
sorted by distance, with `-1/+inf` padding if fewer than k candidates exist. The normal
project setting is k=10. Tie order need not be identical. The validator checks membership,
uniqueness, ID-distance correspondence, order and true boundary-tie equivalence.

## Metrics and units

- `recall10_no_rerank`: overlap of the approximate top ten IDs with the ground truth.
  Library top-C sets must first be sorted by their estimated scores when unordered.
- `cand_recall`: overlap of ground-truth top ten with the entire candidate set.
- `recall10_rerank`: overlap after exact reranking to ten IDs. It uses ground-truth IDs;
  duplicate vectors can yield different tied IDs even when tie-aware correctness passes.
- Candidate-stage QPS starts with queries on the host and ends with IDs and estimated
  distances on the host. Build, correctness, recall and exact CPU rerank are outside this
  timer. Separate `cpu_rerank_ms` values do not make QPS an end-to-end measurement.
- `*_mb` memory columns use MiB (`2^20` bytes). Streaming bandwidth uses decimal GB/s.
  `gpu_peak_mb` is a sampled peak relative to the documented CUDA/cuBLAS baseline;
  it may miss shorter transients. `index_mb + work_mb` is an allocation count, not a
  substitute for the common sampled-peak measurement.
- Numerical Faiss distance validation uses `1e-6 + 1e-4*abs(float64 reference)`; neighbor
  boundary ties separately use relative `1e-4`, with exact zero at zero boundaries.

Final curated CSVs retain actual recall, source file, parameters, batch and measurement
versions. See `measurement.md`, the audit record and its per-file SHA-256 manifest.
