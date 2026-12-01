# CPU reconstruction of probed-list traffic

This diagnostic tests whether unequal IVF list sizes explain the gap between the
uniform-list code-byte bandwidth model and observed scan-kernel time. It does not
modify the index, search kernels, datasets or any GPU timing measurement.

## Run and provenance

- Slurm job: **14996663**, CPU-only `main` partition, four allocated cores, 2 GiB limit,
  five-minute time limit. Host: `a01-05.hpc.usc.edu`.
- All 10,000 queries per dataset; nprobe 16, 32, 64 and 128; chunk size 256.
- The measured diagnostic wall times were 0.619 seconds for SIFT1M and 2.685 seconds
  for DEEP10M, excluding environment activation and Slurm scheduling.
- Inputs are only `meta.json`, `centroids.f32`, `list_offsets.i64` and query vectors.
  No base vectors or compressed codes are scanned.
- CSVs and JSON manifests: `results/audit_probe_traffic_14996663/`; job log:
  `logs/hs_probe_traffic-14996663.out`. Manifests preserve byte sizes, SHA-256 hashes
  of each input and the script, NumPy version, thread settings and host/job identity.
- Script SHA-256 at execution:
  `109e0afb747ea40bf23a65cde841025842b86a9857b165886133aa07aed9f938`.

## Method and limitation

The CPU reconstructs nearest centroids using chunked float64 squared Euclidean
distance and a stable sort (centroid ID breaks exact CPU ties). For each query,
the lengths of its selected IVF lists are summed. The uniform model would visit
`n * nprobe / nlist` vectors per query.

These are **CPU-reconstructed visited-vector traffic proxies**, not GPU DRAM counters
or an exact trace of GPU-selected lists. GPU FP32 GEMM rounding or boundary ties may
select another centroid at the cutoff. The diagnostic counts exact boundary ties
and flags small boundary gaps using the explicit heuristic
`gap <= 1e-5 * max(kth_float64_distance, 1)`; this heuristic is not a formal bound on
GPU rounding error. It also does not account for cache reuse, transaction width,
metadata, compressed-code padding, shared-memory selection or launch overhead.

## Results

| Dataset | nprobe | Uniform vectors/query | CPU proxy mean vectors/query | Proxy / uniform | Exact CPU boundary ties | Small-gap queries / 10,000 |
|---|---:|---:|---:|---:|---:|---:|
| SIFT1M | 16 | 15,625.0 | 17,054.2 | 1.09147 | 0 | 8 |
| SIFT1M | 32 | 31,250.0 | 33,707.6 | 1.07864 | 0 | 13 |
| SIFT1M | 64 | 62,500.0 | 66,333.3 | 1.06133 | 0 | 30 |
| SIFT1M | 128 | 125,000.0 | 130,079.0 | 1.04063 | 0 | 56 |
| DEEP10M | 16 | 39,062.5 | 42,779.4 | 1.09515 | 0 | 14 |
| DEEP10M | 32 | 78,125.0 | 83,808.8 | 1.07275 | 0 | 27 |
| DEEP10M | 64 | 156,250.0 | 163,062.1 | 1.04360 | 0 | 44 |
| DEEP10M | 128 | 312,500.0 | 315,171.3 | 1.00855 | 0 | 93 |

SIFT list sizes range from 308 to 2,807 vectors (mean 976.56; coefficient of variation
0.3167). DEEP list sizes range from 424 to 7,861 (mean 2,441.41; CV 0.3514).
Queries tend to select somewhat larger lists, but the aggregate excess over uniform
traffic is only about 4–6% at nprobe 64.

## Effect on the model error

For the fresh own-method audit (job 14992832), nprobe 64, fused kernels, C=100 for
8/4-bit and C=1000 for 1-bit:

| Dataset | Bits | Observed kernel / uniform streaming model | Observed kernel / CPU-proxy streaming model |
|---|---:|---:|---:|
| SIFT1M | 8 | 1.920x | 1.810x |
| SIFT1M | 4 | 1.586x | 1.495x |
| SIFT1M | 1 | 5.224x | 4.922x |
| DEEP10M | 8 | 1.615x | 1.548x |
| DEEP10M | 4 | 1.449x | 1.388x |
| DEEP10M | 1 | 4.662x | 4.468x |

Unequal probed-list sizes explain only a small part of the gap. They do not explain
away the 8-bit 1.6–1.9x gap, nor the much larger 1-bit gap. The remaining difference
requires metadata traffic, fused selection, memory transaction efficiency and other
costs to be considered; this diagnostic does not isolate those contributions.
The base uniform model is preserved, and the proxy is added as an optional diagnostic,
without changing parameters to force agreement with the observed kernel time.

## Reproduce

From the project root on a CPU compute node with NumPy:

```bash
sbatch scripts/audit_probe_traffic_cpu.sbatch
python3 scripts/test_probe_traffic.py
```

The three small tests cover hand-computed uneven-list traffic, chunk-size invariance,
CPU boundary ties and rejection of invalid/nonfinite inputs. They pass locally.

To augment a model CSV without changing the base model:

```bash
python3 scripts/bandwidth_model.py --dataset deep10m \
  --comparison-dir results/audit_own_components/compare_deep10m \
  --probe-traffic results/audit_probe_traffic_14996663/deep10m.csv \
  --csv results/audit_own_components/model_deep10m.csv
```

The final report summarizer also accepts repeatable `--probe-traffic` inputs. Model
columns with `cpu_probe_proxy_` names must retain their CPU reconstruction qualifier.
