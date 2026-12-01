#!/bin/bash
#SBATCH --job-name=hs_audit_postprocess
#SBATCH --partition=debug
#SBATCH --account=prasanna_933
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Submit after both complete per-dataset jobs, e.g.:
# SIFT_RUN=results/audit_bench_S DEEP_RUN=results/audit_bench_D OUTPUT=results/audit_final \
#   sbatch --dependency=afterok:S:D scripts/audit_postprocess.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Slurm submit directory is required}"
: "${SIFT_RUN:?set SIFT_RUN to the complete SIFT job output}"
: "${DEEP_RUN:?set DEEP_RUN to the complete DEEP job output}"
: "${OUTPUT:?set OUTPUT to a new curated output directory}"
: "${SLURM_JOB_ID:?Slurm job ID is required}"
[[ -d "$SIFT_RUN" && -d "$DEEP_RUN" ]] || { echo 'both input run directories are required' >&2; exit 1; }
[[ ! -e "$OUTPUT" && ! -L "$OUTPUT" ]] || { echo "refusing existing output: $OUTPUT" >&2; exit 1; }
mkdir -p results/audit
PROVENANCE="results/audit/postprocess_${SLURM_JOB_ID}.txt"
[[ ! -e "$PROVENANCE" && ! -L "$PROVENANCE" ]] || { echo "refusing existing provenance: $PROVENANCE" >&2; exit 1; }
{
  date -u
  hostname
  printf 'SLURM_JOB_ID=%s\nSLURM_CPUS_PER_TASK=%s\nSIFT_RUN=%s\nDEEP_RUN=%s\nOUTPUT=%s\n' \
    "$SLURM_JOB_ID" "${SLURM_CPUS_PER_TASK:-unset}" "$SIFT_RUN" "$DEEP_RUN" "$OUTPUT"
  sha256sum scripts/audit_postprocess.sbatch scripts/curate_hs_audit.py \
    scripts/summarize_hs_audit.sh scripts/budget_fit.py scripts/bandwidth_model.py \
    scripts/report_audit_results.py scripts/plot_audit_analysis.py docs/audit_calibration/*.csv
} > "$PROVENANCE"
finish() {
  local status=$?
  trap - EXIT
  printf 'exit_status=%s\n' "$status" >> "$PROVENANCE"
  if [[ -f "$OUTPUT/manifest.json" ]]; then
    cp "$PROVENANCE" "$OUTPUT/postprocess_provenance_${SLURM_JOB_ID}.txt" || status=1
  fi
  exit "$status"
}
trap finish EXIT
source scripts/baseline_env.sh faiss
# Select the existing environment without altering shared packages. Plot support is
# optional and its absence is recorded explicitly; curation/analysis remain required.
python3 -c 'import sys; print(sys.executable); print(sys.version)' >> "$PROVENANCE"
HAVE_PLOTS=0
if python3 -c 'import matplotlib; print("Matplotlib", matplotlib.__version__)' >> "$PROVENANCE" 2>&1; then
  HAVE_PLOTS=1
  echo 'plots=enabled' >> "$PROVENANCE"
else
  echo 'plots=skipped: Matplotlib unavailable in existing Faiss environment' | tee -a "$PROVENANCE"
fi
export MPLBACKEND=Agg
python3 scripts/curate_hs_audit.py --sift-run "$SIFT_RUN" --deep10m-run "$DEEP_RUN" --output "$OUTPUT"
if [[ $HAVE_PLOTS == 1 ]]; then
  bash scripts/summarize_hs_audit.sh "$OUTPUT" --plots
else
  bash scripts/summarize_hs_audit.sh "$OUTPUT"
fi
if [[ $HAVE_PLOTS == 1 ]]; then
  printf 'POSTPROCESS: ALL PASSED %s\n' "$OUTPUT"
else
  printf 'POSTPROCESS: ANALYSIS PASSED; PLOTS SKIPPED %s\n' "$OUTPUT"
fi
