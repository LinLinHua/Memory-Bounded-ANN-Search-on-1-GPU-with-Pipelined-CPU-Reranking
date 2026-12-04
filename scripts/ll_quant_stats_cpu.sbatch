#!/bin/bash
#SBATCH --job-name=ll_quant_stats
#SBATCH --partition=main
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# LL: measured statistics for Fig. 2 of the report (CPU only, no GPU, reads the existing indexes).
#   (1) cos(residual, 1-bit sign code) with and without the random rotation, and energy per dimension
#   (2) how many of the 256 (8-bit) / 16 (4-bit) levels each dimension really uses
# Run from the repository root:  sbatch scripts/ll_quant_stats_cpu.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/baseline_env.sh faiss          # conda env with numpy (same as HS's CPU audit job)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT="results/quant_stats_${SLURM_JOB_ID}"
mkdir -p "$OUT"
hostname
python -u scripts/ll_quant_stats.py --base data/sift/sift_base.fvecs --index data/sift/ivf1024 \
  --out "$OUT/sift"
python -u scripts/ll_quant_stats.py --base data/deep10m/base.10M.fbin --max-base 10000000 \
  --index data/deep10m/ivf4096 --out "$OUT/deep10m"
echo "done: $OUT"
