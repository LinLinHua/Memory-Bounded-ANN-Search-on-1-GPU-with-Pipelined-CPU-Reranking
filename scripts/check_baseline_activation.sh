#!/bin/bash
# Real module/conda activation regression. Imports existing packages; no GPU search.
# Run on a CARC CPU node, or as part of scripts/audit_build.sbatch.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
# Import checks need no BLAS parallelism on login nodes. On a CPU Slurm job,
# bound each import library to that job's CPU allocation. This child script
# does not change the caller or any benchmark process's thread settings.
PROOF_THREADS="${SLURM_CPUS_PER_TASK:-1}"
[[ "$PROOF_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo 'invalid proof CPU allocation' >&2; exit 1; }
export OMP_NUM_THREADS="$PROOF_THREADS" OPENBLAS_NUM_THREADS="$PROOF_THREADS" MKL_NUM_THREADS="$PROOF_THREADS"
check_python() {
  local name=$1
  python - "$name" "${ENV_ROOT:-$PROJECT_DIR/envs}/$name" <<'PY'
import importlib
import json
import os
from pathlib import Path
import sys

name, target = sys.argv[1:]
expected = Path(target).resolve()
actual = Path(sys.prefix).resolve()
assert actual == expected, (name, 'wrong Python prefix', str(actual), str(expected))
assert Path(os.environ['CONDA_PREFIX']).resolve() == expected
module = importlib.import_module('faiss' if name == 'faiss' else 'cuvs')
module_path = Path(module.__file__).resolve()
assert expected in module_path.parents, (name, 'module loaded outside requested environment', str(module_path))
record = dict(environment=name, prefix=str(actual), executable=sys.executable,
              module_file=str(module_path), version=module.__version__)
if name == 'cuvs':
    import cupy
    record['cupy_version'] = cupy.__version__
print(json.dumps(record, sort_keys=True))
PY
}
source scripts/baseline_env.sh cuvs
check_python cuvs
(
  source scripts/baseline_env.sh faiss
  check_python faiss
)
# A nested Faiss activation must not alter the parent's cuVS interpreter.
check_python cuvs
source scripts/baseline_env.sh faiss
check_python faiss
source scripts/baseline_env.sh cuvs
check_python cuvs
echo 'BASELINE ACTIVATION: ALL PASSED (real imports; no GPU search)'
