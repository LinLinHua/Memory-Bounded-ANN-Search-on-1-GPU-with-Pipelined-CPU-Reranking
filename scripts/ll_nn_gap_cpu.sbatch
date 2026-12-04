#!/bin/bash
#SBATCH --job-name=ll_nn_gap
#SBATCH --partition=main
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# LL: estimate error of 8-, 4- and 1-bit codes against the distance gap between true neighbors (CPU only).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/baseline_env.sh faiss
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT="results/nn_gap_${SLURM_JOB_ID}"; mkdir -p "$OUT"; hostname
python -u scripts/ll_nn_gap.py --base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs \
  --index data/sift/ivf1024 --out "$OUT/sift"
python -u scripts/ll_nn_gap.py --base data/deep10m/base.10M.fbin --max-base 10000000 \
  --query data/deep10m/query.public.10K.fbin --index data/deep10m/ivf4096 --out "$OUT/deep10m"
echo "done: $OUT"
