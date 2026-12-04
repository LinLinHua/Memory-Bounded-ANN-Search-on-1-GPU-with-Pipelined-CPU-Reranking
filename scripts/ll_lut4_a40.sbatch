#!/bin/bash
#SBATCH --job-name=ll_lut4
#SBATCH --partition=gpu
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
# LL: 4-bit scan through a shared-memory lookup table (IVF_LUT4) against the arithmetic path, with
# the same binary and settings as results/compare_* (nprobe 64, C 100, batch 128, fused top-C,
# median of 5, host to host):
#   IVF_LUT4=0  arithmetic decode (the current kernel)
#   IVF_LUT4=1  one 16-entry table per dimension
#   IVF_LUT4=2  one 256-entry table per pair of dimensions (one read per code byte)
# --check 20 compares the scan with the CPU decode of the same codes; recall must not change.
# Submit from the project root:
#   sbatch scripts/ll_lut4_a40.sbatch
cd "$SLURM_SUBMIT_DIR"
set -uo pipefail
source scripts/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
BUILD="build/${SLURM_JOB_ID}"
mkdir -p "$BUILD" results/lut4
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
make -f ll.mk BUILD="$BUILD" -j4 "$BUILD/bench_scan" >/dev/null || exit 1
status=0
for DS in ${DATASETS:-sift deep10m}; do
  case "$DS" in
    sift)    DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
                   --gt data/sift/sift_groundtruth.ivecs); IDX=data/sift/ivf1024 ;;
    deep10m) DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
                   --gt data/deep10m/deep10m_groundtruth.ivecs); IDX=data/deep10m/ivf4096 ;;
    *) echo "unknown dataset $DS" >&2; exit 1 ;;
  esac
  for lut in 0 1 2; do
    echo "=== $DS 4-bit IVF_LUT4=$lut"
    IVF_LUT4=$lut "$BUILD/bench_scan" "${DATA[@]}" --index "$IDX" --bits 4 --nprobe 64 --C 100 \
        --topc fused --batch 128 --check 20 --reps 5 --csv "results/lut4/${DS}_lut${lut}_b128.csv" \
      || { echo "FAILED: $DS IVF_LUT4=$lut"; status=1; }
  done
done
rm -rf "$BUILD"
exit $status
