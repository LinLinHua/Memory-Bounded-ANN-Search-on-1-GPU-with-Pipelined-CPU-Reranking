#!/bin/bash
#SBATCH --job-name=ll_cuvs_fill
#SBATCH --partition=debug
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
# LL: the two cuVS rows missing from the comparison in ll_compare_a40.sbatch, measured the same way
# (docs/measurement.md: nprobe 64, C 100, 10,000 queries timed from pinned host memory to candidates
# on the host, one warm-up + median of 5, at batch 128 and with all queries at once):
#   ivf_sq    : cuVS IVF-SQ, 8-bit scalar quantization (same method as our 8-bit and Faiss IVF-SQ8)
#   ivf_pq_b4 : cuVS IVF-PQ with one 4-bit code per dimension (same size as our 4-bit codes)
# Submit from the project root:
#   sbatch scripts/ll_cuvs_fill_a40.sbatch
# CUVS_SCRIPT runs another copy of src/cuvs_baseline.py (one not yet merged).
cd "$SLURM_SUBMIT_DIR"
set -uo pipefail
source scripts/baseline_env.sh cuvs
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -c "import cuvs; print('cuvs', cuvs.__version__)"
status=0
for DS in ${DATASETS:-sift deep10m}; do
  case "$DS" in
    sift)    DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
                   --gt data/sift/sift_groundtruth.ivecs); NLIST=1024 ;;
    deep10m) DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
                   --gt data/deep10m/deep10m_groundtruth.ivecs); NLIST=4096 ;;
    *) echo "unknown dataset $DS" >&2; exit 1 ;;
  esac
  OUT="results/compare_${DS}"
  mkdir -p "$OUT"
  for b in 128 0; do
    echo "=== cuVS IVF-SQ8 and IVF-PQ 4-bit, $DS, batch $b"
    python -u "${CUVS_SCRIPT:-src/cuvs_baseline.py}" "${DATA[@]}" --nlist $NLIST --algo ivf_sq,ivf_pq_b4 \
        --nprobe 64 --C 100 --reps 5 --batch $b --transfer 1 --csv "$OUT/cuvs_fill_b$b.csv" \
      || { echo "FAILED: $DS batch $b"; status=1; }
  done
done
exit $status
