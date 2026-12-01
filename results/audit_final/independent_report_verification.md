# Independent Google report numeric QA

Report export checked: `HS-Audit-2026-11-27/report-after.md`.
Machine-readable checks and exact export SHA-256 are recorded in
`independent_report_verification.json`.

**Final verdict: all 195 numeric/table/source checks passed on the exact final export.**
The stale baseline status sentence was corrected to the completed 216-row replay
status and the new exported bytes were reread. No outstanding report flags remain.

Final export SHA-256:
`778f163f80dba6ce31cde7a161eb62897e0dbbe7df0b1ad15ed7dd2e21b39e1f`.

## Verified

- Completed DEEP fixed-parameter table: all six methods, candidate counts,
  integer-rounded QPS, actual Recall@10 and sampled peak MiB match both the
  preview generation JSON and the immutable final DEEP CSVs.
- Completed SIFT fixed-parameter table: all seven rows and four speed ratios
  match the final table-generation JSON and selected raw CSVs.
- Both compressed budget tables expand to all 12 budget/recall combinations
  per dataset. Each displayed winner, nprobe, C, QPS, actual recall and peak was
  checked against an independently recomputed maximum from the full raw grid.
  Every no-fit entry also agrees with the tested configurations.
- The two completed DEEP stage rows and three completed SIFT stage rows match
  raw candidate/rerank times. Stage-sum and ideal-overlap QPS were recomputed
  independently and checked at displayed precision. DEEP speedup bounds agree.
- Displayed model/probe ratios, CPU streaming predictions, close DEEP median
  lead, PQ lead/footprint ratio and MiB budgets agree with their source data.
- Completion job IDs, 108 rows per dataset, 216 total, elapsed times and
  12-thread allocation match the final completion JSON/provenance. Different
  physical A40 UUIDs across datasets remain explicitly acknowledged.
- All report-generation JSON source hashes match current retained input files.
- Exactly seven original image references remain, in image1–image7 order.
  This is a reference-count check; root separately performed visual QA.
- Historical Table3/Fig7 and the earlier 16-CPU own-method tables are clearly
  labeled as earlier results, superseded by the completed 12-CPU replay.
- Xinyi's pending integrated-pipeline/equality, measured end-to-end QPS,
  P50/P99 latency and scaling tasks remain open. No current section claims a
  measured pipeline or a still-queued GPU replay. Server plotting is correctly
  marked skipped, with local figure generation distinguished.

The final corrected export was rechecked after the last Google edit. This
certifies the exact exported text hash above; a later document edit would need
a fresh export and check.
