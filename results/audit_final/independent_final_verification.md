# Independent final audit verification

**Status: passed.** This check read the completed curated result without changing
its manifest or any measurement CSV. Machine-readable details are in
`independent_final_verification.json`.

## Immutable inputs and complete grids

- All **86 measurement CSVs and 18 provenance files** exactly match their
  published manifest SHA-256 values. CSV row counts match the manifest.
- Each dataset has 43 CSVs and 108 unique expected configurations: 32 own-method,
  36 Faiss, 32 cuVS IVF-PQ/Flat and 8 one-bit quant4 RaBitQ rows. Total: **216**.
- All rows pass finite/positive timing and memory checks, QPS-versus-time
  consistency, recall bounds, dataset/batch/nlist requirements and measurement
  version checks. Baseline transfers are timed; exact reranking is not timed.
- Own-method configurations check at least 200 queries each. Scan/rerank
  mismatch counts are zero. Maximum scan relative error is 1.104e-6 on SIFT
  and 1.055e-6 on DEEP. This is component coverage, separate from the complete
  ground-truth validation previously recorded in job14993169.

## Allocation and source proof

| Dataset | Complete job | Node | Allocated CPUs / OMP | Physical A40 UUID |
|---|---:|---|---|---|
| SIFT1M | 15006097 | b11-09 | 12 / 12 | GPU-3a067b83-9e6b-0685-b881-eec11a9b16c2 |
| DEEP10M | 14998177 | b11-09 | 12 / 12 | GPU-d2a0859f-b0bf-8def-7a88-f2767adf07cb |

Main/helper metadata agree within each dataset, including job ID, node list,
visible device0, GPU inventory and EAGER module loading. Every method within a
dataset shares its allocation. Both datasets use the same A40 model and driver
580.159.04, with different physical GPU UUIDs; no claim of a single physical
GPU across datasets is made.

Every source hash recorded by the main/helper provenance matches the current
private audit source, and the common baseline source hashes agree. Both
explicitly non-startup supplements are present. Their .cpp hashes match the
current files **and the original preserved source archive of commit66064eb**;
Makefile and ll.mk hashes also match. The SIFT supplement was captured while
its job was running, and DEEP's after completion. Binary hashes are retained
as records; absent local binary files were not independently reread.

## Activation repair and environment evidence

The DEEP original main record retains baseline_env.sh hash e835fe9d…, while its
helper/current record uses ce0fa0a6…. The preserved note and repair archive
acknowledge that interpreter-path-only change. Both before files, the after
file, timestamped repair record and real nested-import proof are present and
hash-verified. Source kernels, timing contract and CPU allocation were unchanged.
Both datasets also include their explicit Faiss/cuVS environment lock files.

No selected input file comes from failed SIFT job14998176 or historical/grouped
job14992832. Only complete SIFT15006097 and DEEP14998177 runs are selected.

## Postprocessing and scope

CPU postprocessing job15006098 records exit status0 and **plots skipped** because
its existing server Python environment lacked Matplotlib. Figures subsequently
generated locally are separate outputs; this verification did not visually
review them or modify the 104 manifest-tracked files.

Candidate-search QPS excludes CPU reranking and is not measured pipeline QPS.
Peak memory is a sampled incremental search footprint from an extra untimed
warmed replay; it is neither the whole-process footprint nor proof of a hard
cap at every instant. The documented staging, ID-width, wrapper allocation and
runtime-baseline differences still apply.

Manifest SHA-256:
`e271128c61759f8582c37bd73b4d9d1db829fdb6abfca85165f10c01bb020aaf`.
