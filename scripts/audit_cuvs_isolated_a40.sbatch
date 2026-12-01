#!/bin/bash
#SBATCH --job-name=hs_cuvs_isolated
#SBATCH --partition=debug,gpu
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Isolated cuVS replay: a fresh Python/CUDA process per method and, by default,
# per nprobe/C configuration. This avoids retaining another method's workspace.
#   sbatch scripts/audit_cuvs_isolated_a40.sbatch
#   DATASETS=deep10m ALGOS="ivf_pq_d8 ivf_flat" sbatch scripts/audit_cuvs_isolated_a40.sbatch
# ISOLATE_CONFIGS=0 uses one process per method (faster, but search workspaces can
# carry between parameter settings). Fresh outputs only; RUN_DIR/RESULT_DIR override.
# Faiss PQ C=1000 supplements the main C=100 grid (SKIP_FAISS=1 skips only that supplement).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_MODULE_LOADING=EAGER OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export DATASETS="${DATASETS:-${DATASET:-sift deep10m}}"
RUN="${RUN_DIR:-${RESULT_DIR:-results/audit_cuvs_isolated_${SLURM_JOB_ID}}}"
ISOLATE_CONFIGS="${ISOLATE_CONFIGS:-1}"
[[ "$ISOLATE_CONFIGS" == 0 || "$ISOLATE_CONFIGS" == 1 ]] || {
    echo "ISOLATE_CONFIGS must be 0 or 1" >&2; exit 1;
}
# The main runner may already have created ours/Faiss C=100 files in RUN.
# Refuse all outputs owned by this helper before writing any new CSVs.
for selected_ds in $DATASETS; do
    case "$selected_ds" in sift|deep10m) ;; *) echo "invalid dataset $selected_ds" >&2; exit 1 ;; esac
    existing="$RUN/compare_$selected_ds"
    if [[ -d "$existing" ]] && find "$existing" -maxdepth 1 -type f \
        \( -name 'cuvs_*.csv' -o -name 'rabitq_*.csv' -o -name 'faiss_pq_C1000_b128.csv' \) \
        -print -quit | grep -q .; then
        echo "refusing existing helper CSVs in $existing; choose a fresh RUN_DIR" >&2
        exit 1
    fi
done
mkdir -p "$RUN"
BUILD="build/${SLURM_JOB_ID}_cuvs_isolated"
BIN="$BUILD/cuvs_rabitq_bench"
# Compile on this job's node: -march=native binaries must not be copied between nodes.
source scripts/env.sh
bash scripts/build_cuvs_rabitq.sh "$BIN"
source scripts/baseline_env.sh cuvs
PROVENANCE="$RUN/provenance_cuvs_${SLURM_JOB_ID}.txt"
[[ ! -e "$PROVENANCE" ]] || { echo "refusing existing provenance: $PROVENANCE" >&2; exit 1; }
{
    date -u
    hostname
    cat ORIGINAL_COMMIT 2>/dev/null || git -c safe.directory="$PWD" rev-parse HEAD
    printf 'SLURM_JOB_ID=%s\nisolate_configs=%s\nDATASETS=%s\nOMP_NUM_THREADS=%s\nSLURM_CPUS_PER_TASK=%s\nCUDA_VISIBLE_DEVICES=%s\nSLURM_JOB_NODELIST=%s\nCUDA_MODULE_LOADING=%s\n' \
        "$SLURM_JOB_ID" "$ISOLATE_CONFIGS" "$DATASETS" "$OMP_NUM_THREADS" "$SLURM_CPUS_PER_TASK" \
        "${CUDA_VISIBLE_DEVICES:-unset}" "${SLURM_JOB_NODELIST:-unset}" "$CUDA_MODULE_LOADING"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
    sha256sum src/cuvs_baseline.py src/faiss_baseline.py src/cuvs_rabitq_bench.cu src/dataset_io.h src/cli_utils.h \
        scripts/audit_cuvs_isolated_a40.sbatch scripts/build_cuvs_rabitq.sh \
        scripts/env.sh scripts/baseline_env.sh scripts/module_init.sh "$BIN"
    if [[ -f envs/cuvs.lock.txt ]]; then sha256sum envs/cuvs.lock.txt; fi
    python -c 'import sys, cuvs, cupy; print(sys.version); print("cuVS", cuvs.__version__, "CuPy", cupy.__version__)'
} > "$PROVENANCE"
conda list --explicit > "$RUN/cuvs_environment_${SLURM_JOB_ID}.lock.txt"

run_one() {
    local csv="$1"; shift
    [[ ! -e "$csv" ]] || { echo "refusing existing CSV: $csv" >&2; return 1; }
    printf '%q ' python -u src/cuvs_baseline.py "${DATA[@]}" --nlist "$NLIST" \
        --algo "$algo" --batch 128 --reps 5 --transfer 1 --csv "$csv" "$@" >> "$PROVENANCE"
    printf '\n' >> "$PROVENANCE"
    python -u src/cuvs_baseline.py "${DATA[@]}" --nlist "$NLIST" \
        --algo "$algo" --batch 128 --reps 5 --transfer 1 --csv "$csv" "$@"
}

for ds in $DATASETS; do
    case "$ds" in
        sift) DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
                    --gt data/sift/sift_groundtruth.ivecs); NLIST=1024 ;;
        deep10m) DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
                       --gt data/deep10m/deep10m_groundtruth.ivecs); NLIST=4096 ;;
        *) echo "invalid dataset $ds" >&2; exit 1 ;;
    esac
    OUT="$RUN/compare_$ds"
    mkdir -p "$OUT"
    if [[ "${SKIP_FAISS:-0}" != 1 ]]; then
        faiss_csv="$OUT/faiss_pq_C1000_b128.csv"
        [[ ! -e "$faiss_csv" ]] || { echo "refusing existing CSV: $faiss_csv" >&2; exit 1; }
        # Each index type starts from a fresh CUDA process. Within a method,
        # nprobe grows monotonically at fixed C, as in the main Faiss sweep.
        ( source scripts/baseline_env.sh faiss
          if [[ ! -e "$RUN/faiss_environment_${SLURM_JOB_ID}.lock.txt" ]]; then
              conda list --explicit > "$RUN/faiss_environment_${SLURM_JOB_ID}.lock.txt"
              python -c 'import sys, faiss; print(sys.version); print("Faiss", faiss.__version__)' >> "$PROVENANCE"
          fi
          for faiss_algo in gpu_ivf_pq gpu_ivf_pq_d4 gpu_ivf_pq_d8; do
              echo "=== Faiss PQ supplement $ds $faiss_algo C=1000"
              printf '%q ' python -u src/faiss_baseline.py "${DATA[@]}" --nlist "$NLIST" \
                  --algo "$faiss_algo" --nprobe 16,32,64,128 --C 1000 --batch 128 --reps 5 \
                  --csv "$faiss_csv" >> "$PROVENANCE"
              printf '\n' >> "$PROVENANCE"
              python -u src/faiss_baseline.py "${DATA[@]}" --nlist "$NLIST" \
                  --algo "$faiss_algo" --nprobe 16,32,64,128 --C 1000 --batch 128 --reps 5 \
                  --csv "$faiss_csv"
          done
        )
        # The Faiss activation was in a subshell; the parent remains in cuVS.
    fi
    for algo in ${ALGOS:-ivf_pq ivf_pq_d4 ivf_pq_d8 ivf_flat}; do
        case "$algo" in ivf_pq|ivf_pq_d4|ivf_pq_d8|ivf_flat) ;; *) echo "invalid algo $algo" >&2; exit 1 ;; esac
        if [[ "$ISOLATE_CONFIGS" == 1 ]]; then
            for np in 16 32 64 128; do
                for C in 100 1000; do
                    echo "=== isolated cuVS $ds $algo nprobe=$np C=$C"
                    run_one "$OUT/cuvs_${algo}_np${np}_C${C}_b128.csv" --nprobe "$np" --C "$C"
                done
            done
        else
            echo "=== isolated cuVS $ds $algo (parameter sweep in one process)"
            run_one "$OUT/cuvs_${algo}_b128.csv" --nprobe 16,32,64,128 --C 100,1000
        fi
    done
    # A fresh RaBitQ process for every parameter pair also prevents a previous
    # search's retained workspace from inflating a later row's memory reading.
    for np in 16 32 64 128; do
        for C in 100 1000; do
            csv="$OUT/rabitq_np${np}_C${C}_b128.csv"
            [[ ! -e "$csv" ]] || { echo "refusing existing CSV: $csv" >&2; exit 1; }
            echo "=== isolated RaBitQ $ds nprobe=$np C=$C"
            printf '%q ' "$BIN" "${DATA[@]}" --nlist "$NLIST" --bits 1 --mode quant4 \
                --nprobe "$np" --C "$C" --batch 128 --reps 5 --transfer 1 --warmup 0 \
                --csv "$csv" >> "$PROVENANCE"
            printf '\n' >> "$PROVENANCE"
            "$BIN" "${DATA[@]}" --nlist "$NLIST" --bits 1 --mode quant4 \
                --nprobe "$np" --C "$C" --batch 128 --reps 5 --transfer 1 --warmup 0 --csv "$csv"
        done
    done
done
echo "CUVS ISOLATED AUDIT: ALL PASSED $RUN"
