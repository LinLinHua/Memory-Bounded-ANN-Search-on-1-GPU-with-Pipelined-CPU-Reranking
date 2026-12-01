#!/bin/bash
#SBATCH --job-name=hs_probe_traffic
#SBATCH --partition=main
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/baseline_env.sh faiss
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT="results/audit_probe_traffic_${SLURM_JOB_ID}"
mkdir -p "$OUT"
python -u scripts/audit_probe_traffic.py --dataset sift --index data/sift/ivf1024 \
  --queries data/sift/sift_query.fvecs --csv "$OUT/sift.csv" --manifest "$OUT/sift.manifest.json"
python -u scripts/audit_probe_traffic.py --dataset deep10m --index data/deep10m/ivf4096 \
  --queries data/deep10m/query.public.10K.fbin --csv "$OUT/deep10m.csv" --manifest "$OUT/deep10m.manifest.json"
