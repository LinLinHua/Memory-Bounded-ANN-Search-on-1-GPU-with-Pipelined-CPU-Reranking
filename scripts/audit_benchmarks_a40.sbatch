#!/bin/bash
#SBATCH --job-name=hs_audit_bench
#SBATCH --partition=debug,gpu
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# One invocation, fresh results only; each method runs sequentially on the same GPU.
# Set DATASETS=sift or DATASETS=deep10m for independently schedulable complete runs.
# RUN_DIR (or RESULT_DIR) overrides the new run root; existing roots are refused.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_MODULE_LOADING=EAGER OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
# DATASETS is canonical; DATASET is a convenience alias for one dataset.
export DATASETS="${DATASETS:-${DATASET:-sift deep10m}}"
RUN="${RUN_DIR:-${RESULT_DIR:-results/audit_bench_${SLURM_JOB_ID}}}"
BUILD="build/${SLURM_JOB_ID}_audit"
[[ ! -e "$RUN" ]] || { echo "refusing existing run: $RUN" >&2; exit 1; }
mkdir -p "$RUN" "$BUILD"
{
    date -u; hostname
    printf 'SLURM_JOB_ID=%s\nDATASETS=%s\nOMP_NUM_THREADS=%s\nSLURM_CPUS_PER_TASK=%s\nCUDA_VISIBLE_DEVICES=%s\nSLURM_JOB_NODELIST=%s\nCUDA_MODULE_LOADING=%s\n' \
        "$SLURM_JOB_ID" "$DATASETS" "$OMP_NUM_THREADS" "$SLURM_CPUS_PER_TASK" \
        "${CUDA_VISIBLE_DEVICES:-unset}" "${SLURM_JOB_NODELIST:-unset}" "$CUDA_MODULE_LOADING"
    cat ORIGINAL_COMMIT 2>/dev/null || git -c safe.directory="$PWD" rev-parse HEAD
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    sha256sum src/*.cu src/*.py src/*.h src/*.cuh scripts/audit_benchmarks_a40.sbatch scripts/env.sh scripts/baseline_env.sh scripts/build_cuvs_rabitq.sh scripts/module_init.sh scripts/audit_cuvs_isolated_a40.sbatch envs/*.lock.txt
} > "$RUN/provenance.txt"
source scripts/env.sh
make -f ll.mk BUILD="$BUILD" -j4 "$BUILD/bench_scan"
for ds in $DATASETS; do
    case "$ds" in
        sift) DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
                    --gt data/sift/sift_groundtruth.ivecs); NLIST=1024; IDX=data/sift/ivf1024 ;;
        deep10m) DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
                       --gt data/deep10m/deep10m_groundtruth.ivecs); NLIST=4096; IDX=data/deep10m/ivf4096 ;;
        *) echo "invalid dataset $ds"; exit 1 ;;
    esac
    OUT="$RUN/compare_$ds"
    mkdir -p "$OUT"
    echo "=== OURS $ds"
    ( source scripts/env.sh
      for bits in 8 4 1; do
        for np in 16 32 64 128; do
          for C in 100 1000; do
            topcs=fused; [[ $bits != 1 ]] || topcs="fused select"
            for topc in $topcs; do
              # Fresh process: no workspace oversized for another row's nprobe/C.
              "$BUILD/bench_scan" "${DATA[@]}" --index "$IDX" --bits "$bits" \
                --nprobe "$np" --C "$C" --topc "$topc" --batch 128 \
                --check 200 --reps 5 --csv "$OUT/ours_b128.csv"
            done
          done
        done
      done
    )
    echo "=== FAISS $ds"
    ( source scripts/baseline_env.sh faiss
      for algo in gpu_ivf_sq8 gpu_ivf_sq4 gpu_ivf_pq gpu_ivf_pq_d4 gpu_ivf_pq_d8 gpu_ivf_flat; do
        python -u src/faiss_baseline.py "${DATA[@]}" --nlist "$NLIST" --algo "$algo" \
          --nprobe 16,32,64,128 --C 100 --batch 128 --reps 5 --csv "$OUT/faiss_b128.csv"
      done
    )

done
RUN_DIR="$RUN" bash scripts/audit_cuvs_isolated_a40.sbatch
echo "BENCHMARK AUDIT: ALL PASSED $RUN"
