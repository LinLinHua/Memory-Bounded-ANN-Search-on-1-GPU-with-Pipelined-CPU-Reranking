# Audited candidate-search and budget results

Input: `results/audit_final`. One batch size: 128. All QPS measures candidate search from host queries to host candidates; exact CPU reranking is outside that timer.

Memory is the sampled peak in MiB after the documented common runtime baseline. Budget feasibility is a post-hoc filter on that peak, not an enforced-B rerun. A common Recall@10 target is a lower bound; actual recalls are listed.

## Fixed-parameter comparison (nprobe 64)

These ratios reproduce the table-3 style comparison, with actual recall displayed. They are not claims of exactly identical recall or global ANN optimality.

| Dataset | Ours | C | Ours QPS / R@10 / MiB | Baseline | Baseline QPS / R@10 / MiB | QPS ratio |
|---|---|---|---|---|---|---|
| sift | 8-bit fused | 100 | 34,969 / 0.99547 / 146.0 | gpu_ivf_sq8 | 29,989 / 0.99577 / 154.0 | 1.166x |
| sift | 4-bit fused | 100 | 74,068 / 0.99547 / 84.0 | gpu_ivf_sq4 | 27,131 / 0.99576 / 92.0 | 2.730x |
| sift | 1-bit fused | 1000 | 56,780 / 0.99543 / 102.0 | ivf_rabitq_b1 | 32,149 / 0.99548 / 590.0 | 1.766x |
| sift | 1-bit select | 1000 | 76,926 / 0.99543 / 154.0 | ivf_rabitq_b1 | 32,149 / 0.99548 / 590.0 | 2.393x |
| deep10m | 8-bit fused | 100 | 22,855 / 0.98645 / 976.0 | gpu_ivf_sq8 | 18,332 / 0.98747 / 988.0 | 1.247x |
| deep10m | 4-bit fused | 100 | 47,271 / 0.98480 / 518.0 | gpu_ivf_sq4 | 16,172 / 0.98668 / 528.0 | 2.923x |
| deep10m | 1-bit fused | 1000 | 47,743 / 0.98348 / 314.0 | ivf_rabitq_b1 | 14,322 / 0.98590 / 1074.0 | 3.333x |
| deep10m | 1-bit select | 1000 | 44,380 / 0.98376 / 606.0 | ivf_rabitq_b1 | 14,322 / 0.98590 / 1074.0 | 3.099x |

## sift: best tested configuration under each budget

Tested nprobe: [16, 32, 64, 128]; candidate counts: [100, 1000]. SQ, PQ, RaBitQ and own methods are included only when present in the curated input.

Recall@10 >= 0.90

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 30.5 | No tested fit | — | — | — | — |
| 1/8 | 61.0 | ours | 1-bit fused, np=16, C=100 | 181,933 | 0.91281 | 40.0 |
| 1/4 | 122.1 | ours | 1-bit select, np=16, C=100 | 270,368 | 0.91280 | 74.0 |
| 1/2 | 244.1 | ours | 1-bit select, np=16, C=100 | 270,368 | 0.91280 | 74.0 |

Recall@10 >= 0.95

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 30.5 | No tested fit | — | — | — | — |
| 1/8 | 61.0 | ours | 1-bit fused, np=64, C=100 | 60,638 | 0.95923 | 46.0 |
| 1/4 | 122.1 | ours | 4-bit fused, np=32, C=100 | 130,405 | 0.97863 | 78.0 |
| 1/2 | 244.1 | ours | 4-bit fused, np=32, C=100 | 130,405 | 0.97863 | 78.0 |

Recall@10 >= 0.99

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 30.5 | No tested fit | — | — | — | — |
| 1/8 | 61.0 | No tested fit | — | — | — | — |
| 1/4 | 122.1 | ours | 4-bit fused, np=64, C=100 | 74,068 | 0.99547 | 84.0 |
| 1/2 | 244.1 | ours | 1-bit select, np=64, C=1000 | 76,926 | 0.99543 | 154.0 |

## deep10m: best tested configuration under each budget

Tested nprobe: [16, 32, 64, 128]; candidate counts: [100, 1000]. SQ, PQ, RaBitQ and own methods are included only when present in the curated input.

Recall@10 >= 0.90

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 228.9 | No tested fit | — | — | — | — |
| 1/8 | 457.8 | ours | 1-bit fused, np=16, C=1000 | 142,285 | 0.91681 | 266.0 |
| 1/4 | 915.5 | ours | 4-bit fused, np=16, C=100 | 153,210 | 0.91604 | 512.0 |
| 1/2 | 1831.1 | ours | 4-bit fused, np=16, C=100 | 153,210 | 0.91604 | 512.0 |

Recall@10 >= 0.95

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 228.9 | No tested fit | — | — | — | — |
| 1/8 | 457.8 | ours | 1-bit fused, np=32, C=1000 | 86,258 | 0.96231 | 282.0 |
| 1/4 | 915.5 | ours | 1-bit fused, np=32, C=1000 | 86,258 | 0.96231 | 282.0 |
| 1/2 | 1831.1 | ours | 1-bit fused, np=32, C=1000 | 86,258 | 0.96231 | 282.0 |

Recall@10 >= 0.99

| Budget / raw | B (MiB) | Winner | Configuration | Candidate QPS | R@10 | Peak MiB |
|---|---|---|---|---|---|---|
| 1/16 | 228.9 | No tested fit | — | — | — | — |
| 1/8 | 457.8 | ours | 1-bit fused, np=128, C=1000 | 25,542 | 0.99201 | 378.0 |
| 1/4 | 915.5 | cuvs | ivf_pq_d4, np=128, C=100 | 27,468 | 0.99186 | 792.0 |
| 1/2 | 1831.1 | cuvs | ivf_pq_d4, np=128, C=100 | 27,468 | 0.99186 | 792.0 |

## Stage tradeoffs: measured components, estimated full-search behavior

The following rows use nprobe 64 and show the main fused configurations. Stage-sum and ideal-overlap QPS are arithmetic estimates from separately measured stage totals; neither is a pipeline measurement.

| Dataset | Bits / C | Candidate ms | CPU rerank ms | Candidate QPS | Stage-sum estimate QPS | Ideal-overlap estimate QPS | Ideal speedup bound |
|---|---|---|---|---|---|---|---|
| sift | 8 / 100 | 285.967 | 13.162 | 34,969 | 33,430 | 34,969 | 1.046x |
| sift | 4 / 100 | 135.011 | 13.269 | 74,068 | 67,440 | 74,068 | 1.098x |
| sift | 1 / 1000 | 176.120 | 135.744 | 56,780 | 32,065 | 56,779 | 1.771x |
| deep10m | 8 / 100 | 437.534 | 9.494 | 22,855 | 22,370 | 22,855 | 1.022x |
| deep10m | 4 / 100 | 211.546 | 10.265 | 47,271 | 45,083 | 47,271 | 1.049x |
| deep10m | 1 / 1000 | 209.455 | 78.563 | 47,743 | 34,720 | 47,743 | 1.375x |

## Bandwidth-model scope

Reference streaming rates: GPU 590.75 GB/s; CPU 24.50 GB/s. Versioned inputs and hashes are in docs/audit_calibration/README.md. The GPU model assumes uniform list lengths and counts code bytes only. The CPU calibration is from a SIFT synthetic-candidate microbenchmark and may not transfer to real candidates or DEEP10M. Metadata, selection, cache reuse, imbalance and launch/copy overhead are omitted. This is a simplified streaming model, not a strict time bound.

The absence of a tested fit does not prove global infeasibility. No conclusion about measured pipeline throughput, single-query P50/P99 latency or full CPU thread scaling follows from these candidate-search results.

## CPU-reconstructed probed-list traffic diagnostic

This optional diagnostic reconstructs nearest centroids in float64 on the CPU. It is a visited-vector proxy, not measured GPU DRAM traffic; GPU FP32 rounding or boundary tie breaking may differ. The uniform model remains unchanged; the added proxy fields isolate the effect of nonuniform probed-list sizes.

| Dataset | nprobe | Proxy visits / uniform | Exact boundary ties | Small-boundary-gap queries | Source |
|---|---|---|---|---|---|
| deep10m | 16 | 1.09515 | 0 | 14 | `results/audit_probe_traffic_14996663/deep10m.csv` |
| deep10m | 32 | 1.07275 | 0 | 27 | `results/audit_probe_traffic_14996663/deep10m.csv` |
| deep10m | 64 | 1.04360 | 0 | 44 | `results/audit_probe_traffic_14996663/deep10m.csv` |
| deep10m | 128 | 1.00855 | 0 | 93 | `results/audit_probe_traffic_14996663/deep10m.csv` |
| sift | 16 | 1.09147 | 0 | 8 | `results/audit_probe_traffic_14996663/sift.csv` |
| sift | 32 | 1.07864 | 0 | 13 | `results/audit_probe_traffic_14996663/sift.csv` |
| sift | 64 | 1.06133 | 0 | 30 | `results/audit_probe_traffic_14996663/sift.csv` |
| sift | 128 | 1.04063 | 0 | 56 | `results/audit_probe_traffic_14996663/sift.csv` |

List imbalance can raise the bytes scanned, but this diagnostic alone cannot explain metadata reads, fused selection, memory transaction efficiency, cache reuse or launch overhead. The proxy-adjusted model errors are preserved in bandwidth_model.csv rather than being presented as a fitted predictor.
