#!/bin/bash
#SBATCH --job-name=ll_code_error
#SBATCH --partition=main
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# LL: measured error of 8-, 4- and 1-bit codes (CPU only, reads the existing indexes).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/baseline_env.sh faiss
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT="results/code_error_${SLURM_JOB_ID}"; mkdir -p "$OUT"; hostname
python -u scripts/ll_code_error.py --base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs \
  --index data/sift/ivf1024 --out "$OUT/sift"
python -u scripts/ll_code_error.py --base data/deep10m/base.10M.fbin --max-base 10000000 \
  --query data/deep10m/query.public.10K.fbin --index data/deep10m/ivf4096 --out "$OUT/deep10m"
echo "done: $OUT"
