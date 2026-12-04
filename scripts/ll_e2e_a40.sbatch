#!/bin/bash
#SBATCH --job-name=ll_e2e
#SBATCH --partition=gpu
#SBATCH --account=prasanna_933
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out
# LL: end-to-end throughput (GPU candidates + exact CPU rerank to the top 10) for every method in
# the comparison, on one A40 node, all with the same CPU rerank (src/cpu_rerank.cpp, OpenMP + SIMD,
# 16 threads), nprobe 64, batch 128, 10,000 queries, one warm-up + median of 5, host to host:
#   ours  : bench_pipeline (XJ): sequential per batch, bulk, and pipelined (GPU scan of batch b+1
#           overlaps the CPU rerank of batch b); 4-bit also through the lookup tables (IVF_LUT4=1,2)
#   Faiss : GPU IVF-SQ8, IVF-SQ4, IVF-Flat; cuVS: IVF-Flat, IVF-SQ8, IVF-PQ 4-bit, IVF-RaBitQ 1/4-bit
#           sequential per batch: library candidates for a batch, then our CPU rerank of that batch
# C = 100 (8- and 4-bit codes, PQ, Flat); C = 1,000 for 1-bit codes and RaBitQ (also C = 100).
# SRC points at the sources to build and run (default src/); results go to results/e2e/.
# Submit from the project root:
#   SRC=$HOME/ll_ann/e2e/src sbatch scripts/ll_e2e_a40.sbatch
cd "$SLURM_SUBMIT_DIR"
set -uo pipefail
SRC="${SRC:-src}"
B="build/${SLURM_JOB_ID}"
OUT=results/e2e
mkdir -p "$B" "$OUT"
export OMP_NUM_THREADS=16 CUDA_MODULE_LOADING=EAGER
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; lscpu | grep "Model name"
status=0

# ---- builds: our pipeline, the C rerank library for Python, RaBitQ with the same rerank
( source scripts/env.sh
  nvcc -std=c++17 -O3 -arch=sm_86 -Xcompiler "-march=native -fopenmp" "$SRC/bench_pipeline.cu" \
      "$SRC/ivf_scan.cu" "$SRC/gpu_distance.cu" "$SRC/cpu_rerank.cpp" -lcublas -o "$B/bench_pipeline"
  g++ -O3 -march=native -fopenmp -shared -fPIC "$SRC/cpu_rerank.cpp" "$SRC/cpu_rerank_capi.cpp" \
      -Wl,-rpath,"$(dirname "$(g++ -print-file-name=libgomp.so)")" -o "$B/libcpu_rerank.so" ) || exit 1
ENV="${ENV_ROOT:-$PWD/envs}/cuvs"
( source scripts/env.sh  # gcc 13 for C++20 (<source_location>); nvcc and libraries from the cuvs env
"$ENV/bin/nvcc" -ccbin "$(which g++)" -std=c++20 -O3 -arch=sm_86 --expt-extended-lambda --expt-relaxed-constexpr \
    -Xcompiler "-fopenmp -march=native" -I"$ENV/include/rapids" -I"$ENV/include" \
    -I"$ENV/targets/x86_64-linux/include" -I"$SRC" "$SRC/cuvs_rabitq_bench.cu" "$SRC/cpu_rerank.cpp" \
    -o "$B/cuvs_rabitq_bench" -L"$ENV/lib" -lcuvs -lrmm -lrapids_logger -lcublas -lcudart \
    -Xlinker -rpath="$ENV/lib" ) || exit 1
LIB="$PWD/$B/libcpu_rerank.so"

for DS in ${DATASETS:-sift deep10m}; do
  case "$DS" in
    sift)    DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
                   --gt data/sift/sift_groundtruth.ivecs); NLIST=1024; IDX=data/sift/ivf1024 ;;
    deep10m) DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
                   --gt data/deep10m/deep10m_groundtruth.ivecs); NLIST=4096; IDX=data/deep10m/ivf4096 ;;
    *) echo "unknown dataset $DS" >&2; exit 1 ;;
  esac

  # ours
  ( source scripts/env.sh
    for cfg in "8 100 0" "4 100 0" "4 100 1" "4 100 2" "1 100 0" "1 1000 0"; do
      read -r bits C lut <<< "$cfg"
      echo "=== ours $DS: $bits-bit C $C IVF_LUT4=$lut"
      IVF_LUT4=$lut "$B/bench_pipeline" "${DATA[@]}" --index "$IDX" --label "${DS}_lut${lut}" \
          --bits "$bits" --topc fused --nprobe 64 --C "$C" --batch 128 --reps 5 \
          --csv "$OUT/ours_pipeline.csv" || echo "FAILED: ours $DS $cfg"
    done ) || status=1

  # Faiss
  ( source scripts/baseline_env.sh faiss
    echo "=== Faiss $DS"
    python -u "$SRC/faiss_baseline.py" "${DATA[@]}" --nlist $NLIST \
        --algo gpu_ivf_sq8,gpu_ivf_sq4,gpu_ivf_flat --nprobe 64 --C 100 --reps 5 --batch 128 \
        --csv "$OUT/faiss_cand_$DS.csv" --e2e-lib "$LIB" --e2e-csv "$OUT/e2e_$DS.csv" ) \
    || { echo "FAILED: Faiss $DS"; status=1; }

  # cuVS
  ( source scripts/baseline_env.sh cuvs
    echo "=== cuVS $DS"
    python -u "$SRC/cuvs_baseline.py" "${DATA[@]}" --nlist $NLIST --algo ivf_flat,ivf_sq,ivf_pq_b4 \
        --nprobe 64 --C 100 --reps 5 --batch 128 --transfer 1 --csv "$OUT/cuvs_cand_$DS.csv" \
        --e2e-lib "$LIB" --e2e-csv "$OUT/e2e_$DS.csv"
    echo "=== cuVS RaBitQ $DS"
    "$B/cuvs_rabitq_bench" "${DATA[@]}" --nlist $NLIST --bits 1,4 --nprobe 64 --C 100,1000 \
        --reps 5 --batch 128 --transfer 1 --csv "$OUT/rabitq_cand_$DS.csv" --e2e-csv "$OUT/e2e_$DS.csv" ) \
    || { echo "FAILED: cuVS $DS"; status=1; }
done
rm -rf "$B"
exit $status
