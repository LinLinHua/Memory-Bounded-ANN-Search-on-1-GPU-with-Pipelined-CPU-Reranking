#!/bin/bash
#SBATCH --job-name=hs_cuvs_baseline
#SBATCH --partition=debug
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# HS: cuVS IVF-Flat and optional IVF-PQ at three code sizes (pq_dim d/2, d/4, d/8),
# with host-to-host timing and device memory,
# using src/cuvs_baseline.py and the shared cuvs environment (sbatch
# scripts/install_baselines.sbatch). LL's ll_day11_cuvs_a40.sbatch adds the Nsight profile.
# Submit from the project root:
#   sbatch scripts/cuvs_baseline_a40.sbatch                  # SIFT1M and DEEP10M
#   DATASETS=sift sbatch scripts/cuvs_baseline_a40.sbatch    # one dataset
# Other src/cuvs_baseline.py options can be passed as arguments, e.g. --nprobe 8,16,32,64,128.
# Fresh outputs default to results/hs_cuvs_<jobid>/; RUN_DIR (or RESULT_DIR) overrides it.
# Existing output CSVs are rejected. ALGOS picks types; CSV_TAG adds a filename suffix.
# The current cuVS Python runner has no SQ/CAGRA/refine path. Use cuvs_rabitq_a40.sbatch for RaBitQ.
# CUVS_SCRIPT runs another copy of src/cuvs_baseline.py (e.g. one not yet merged).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/baseline_env.sh cuvs
RUN="${RUN_DIR:-${RESULT_DIR:-results/hs_cuvs_${SLURM_JOB_ID}}}"
mkdir -p "$RUN"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK CUDA_MODULE_LOADING=EAGER

SIFT=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
      --gt data/sift/sift_groundtruth.ivecs --nlist 1024)
DEEP=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
      --gt data/deep10m/deep10m_groundtruth.ivecs --nlist 4096)

hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
git rev-parse --short HEAD 2>/dev/null || true

for ds in ${DATASETS:-sift deep10m}; do
    case "$ds" in
        sift)    args=("${SIFT[@]}") ;;
        deep10m) args=("${DEEP[@]}") ;;
        *) echo "unknown dataset $ds" >&2; exit 1 ;;
    esac
    csv="$RUN/cuvs_budget_${ds}${CSV_TAG:-}.csv"
    if [[ -e "$csv" ]]; then echo "refusing existing output: $csv" >&2; exit 1; fi
    echo "=== cuVS on $ds"
    python -u "${CUVS_SCRIPT:-src/cuvs_baseline.py}" "${args[@]}" \
        --algo "${ALGOS:-ivf_flat,ivf_pq,ivf_pq_d4,ivf_pq_d8}" \
        --csv "$csv" "$@"
done
