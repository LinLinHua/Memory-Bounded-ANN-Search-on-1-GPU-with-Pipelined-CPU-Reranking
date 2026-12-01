#!/bin/bash
# Representative allocator enforcement + independently sampled peak checks.
set -euo pipefail
BIN=${1:?bench_scan executable required}
OUT=${2:?artifact directory required}
for ds in sift deep10m; do
    if [[ $ds == sift ]]; then
        DATA=(--base data/sift/sift_base.fvecs --query data/sift/sift_query.fvecs
              --gt data/sift/sift_groundtruth.ivecs --index data/sift/ivf1024)
        B=122  # floor(raw FP32 / 4), MiB
    else
        DATA=(--base data/deep10m/base.10M.fbin --query data/deep10m/query.public.10K.fbin
              --gt data/deep10m/deep10m_groundtruth.ivecs --index data/deep10m/ivf4096)
        B=915
    fi
    ARGS=(--bits 4 --nprobe 64 --C 100 --batch 128 --topc fused --reps 1 --check 20)
    "$BIN" "${DATA[@]}" "${ARGS[@]}" --budget-mb "$B" \
        --csv "$OUT/${ds}_allocator_fit.csv" > "$OUT/${ds}_allocator_fit.log" 2>&1
    python3 - "$OUT/${ds}_allocator_fit.csv" "$B" <<'PY'
import csv, sys
rows=list(csv.DictReader(open(sys.argv[1])))
assert rows and all(float(r['gpu_peak_mb']) <= float(sys.argv[2]) for r in rows), rows
print('PASS allocator fit + sampled peak:', sys.argv[1], sys.argv[2], 'MiB')
PY
    if "$BIN" "${DATA[@]}" "${ARGS[@]}" --budget-mb 1 > "$OUT/${ds}_allocator_reject.log" 2>&1; then
        echo "FAIL: tiny GPU budget unexpectedly accepted"; exit 1
    fi
    grep -q 'budget exceeded' "$OUT/${ds}_allocator_reject.log"
    echo "PASS allocator rejects 1 MiB: $ds"
done
