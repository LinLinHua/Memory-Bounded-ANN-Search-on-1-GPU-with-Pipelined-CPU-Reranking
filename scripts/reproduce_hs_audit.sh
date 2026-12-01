#!/bin/bash
# Submit from the project root on CARC; every dataset gets a complete fresh job.
set -euo pipefail
mkdir -p logs results/audit
# Two independently scheduled jobs must not inherit one shared output override.
# These are changed only in this script process, never in the caller's shell.
unset RUN_DIR RESULT_DIR DATASET DATASETS
submit() {
  local response job
  response=$(sbatch --parsable "$@") || return $?
  job=${response%%;*}  # Slurm may append a cluster name to --parsable output.
  [[ "$job" =~ ^[0-9]+$ ]] || { echo "invalid sbatch job receipt: $response" >&2; return 1; }
  printf '%s' "$job"
}
data_job=$(submit --partition=debug --account=prasanna_933 \
  --cpus-per-task=1 --mem=1G --time=00:15:00 --job-name=hs_audit_data \
  --output='logs/hs_audit_data-%j.out' \
  --wrap='python3 scripts/audit_data.py --json results/audit/data_integrity_${SLURM_JOB_ID}.json')
build_job=$(submit scripts/audit_build.sbatch)
checks_job=$(submit --partition=debug,gpu \
  --dependency="afterok:${data_job}:${build_job}" scripts/check_correctness_a40.sbatch)
sift_job=$(submit --partition=debug,gpu --cpus-per-task=12 --mem=16G --time=00:15:00 \
  --export=ALL,DATASETS=sift --dependency="afterok:${checks_job}" scripts/audit_benchmarks_a40.sbatch)
deep_job=$(submit --partition=debug,gpu --cpus-per-task=12 --mem=16G --time=00:35:00 \
  --export=ALL,DATASETS=deep10m --dependency="afterok:${checks_job}" scripts/audit_benchmarks_a40.sbatch)
FINAL="results/audit_final_${sift_job}_${deep_job}"
post_job=$(SIFT_RUN="results/audit_bench_${sift_job}" DEEP_RUN="results/audit_bench_${deep_job}" OUTPUT="$FINAL" \
  submit --export=ALL --dependency="afterok:${sift_job}:${deep_job}" scripts/audit_postprocess.sbatch)
printf 'Submitted data: %s\nBuild: %s\nCorrectness: %s\nComplete SIFT: %s\nComplete DEEP: %s\n' \
  "$data_job" "$build_job" "$checks_job" "$sift_job" "$deep_job"
printf 'Dependent CPU postprocessing: %s\n' "$post_job"
printf '\nAfter BOTH benchmark jobs succeed, the CPU job automatically curates with:\n'
printf 'python3 scripts/curate_hs_audit.py --sift-run results/audit_bench_%s --deep10m-run results/audit_bench_%s --output %s\n' \
  "$sift_job" "$deep_job" "$FINAL"
printf '\nAnalysis output: %s\nMatplotlib plots are generated only when available; any skip is explicit.\n' "$FINAL"
printf 'To rerun analysis after successful curation: bash scripts/summarize_hs_audit.sh %s\n' "$FINAL"
