#!/bin/bash
# CPU postprocessing. --plots additionally requires Matplotlib.
set -euo pipefail
usage() {
  echo 'usage: bash scripts/summarize_hs_audit.sh CURATED_RUN [--plots]' >&2
  echo '   or: bash scripts/summarize_hs_audit.sh --sift-run SIFT --deep10m-run DEEP --output FINAL [--plots]' >&2
  exit 2
}
[[ $# -gt 0 ]] || usage
PLOTS=0
if [[ $1 == --* ]]; then
  SIFT_RUN= DEEP_RUN= RUN=
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --sift-run) [[ $# -ge 2 && -n $2 ]] || usage; SIFT_RUN=$2; shift 2 ;;
      --deep10m-run) [[ $# -ge 2 && -n $2 ]] || usage; DEEP_RUN=$2; shift 2 ;;
      --output) [[ $# -ge 2 && -n $2 ]] || usage; RUN=$2; shift 2 ;;
      --plots) PLOTS=1; shift ;;
      *) usage ;;
    esac
  done
  [[ -n $SIFT_RUN && -n $DEEP_RUN && -n $RUN ]] || usage
  python3 scripts/curate_hs_audit.py --sift-run "$SIFT_RUN" --deep10m-run "$DEEP_RUN" --output "$RUN"
else
  RUN=$1; shift
  if [[ ${1:-} == --plots ]]; then PLOTS=1; shift; fi
  [[ $# -eq 0 ]] || usage
  # Backward compatibility: a complete old combined job can be curated once.
  if [[ ! -f "$RUN/manifest.json" ]]; then
    python3 scripts/curate_hs_audit.py --main "$RUN" --isolated "$RUN" --output "$RUN/curated"
    RUN="$RUN/curated"
  fi
fi
for ds in sift deep10m; do
  python3 scripts/budget_fit.py --dataset "$ds" --comparison-dir "$RUN/compare_$ds" \
    --batch 128 --csv "$RUN/budget_$ds.csv"
  python3 scripts/bandwidth_model.py --dataset "$ds" --comparison-dir "$RUN/compare_$ds" \
    --batch 128 --csv "$RUN/model_$ds.csv" --budget-csv "$RUN/model_choices_$ds.csv"
done
python3 scripts/report_audit_results.py --run "$RUN"
if [[ $PLOTS == 1 ]]; then
  python3 scripts/plot_audit_analysis.py --sift-dir "$RUN/compare_sift" \
    --deep10m-dir "$RUN/compare_deep10m" --output "$RUN/figures"
fi
