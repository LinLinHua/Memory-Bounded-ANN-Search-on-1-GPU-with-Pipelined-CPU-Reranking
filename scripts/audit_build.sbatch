#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --job-name=hs_audit_build
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
make -f ll.mk BUILD="build/${SLURM_JOB_ID}_compile" -j2 "build/${SLURM_JOB_ID}_compile/bench_scan" "build/${SLURM_JOB_ID}_compile/gpu_bruteforce"
bash scripts/build_cuvs_rabitq.sh "build/${SLURM_JOB_ID}_compile/cuvs_rabitq_bench"
source scripts/baseline_env.sh faiss
bash scripts/check_baseline_activation.sh
python scripts/test_audit_data.py
python scripts/test_check_correctness.py
python scripts/test_budget_analysis.py
python scripts/check_baseline_helpers.py
python scripts/check_runner_failures.py
python scripts/check_launcher_outputs.py
python scripts/test_curate_hs_audit.py
python scripts/test_hs_workflow.py
python -m py_compile scripts/audit_data.py scripts/budget_fit.py scripts/bandwidth_model.py src/faiss_baseline.py src/cuvs_baseline.py
echo "BUILD AND CPU REGRESSIONS: ALL PASSED"
