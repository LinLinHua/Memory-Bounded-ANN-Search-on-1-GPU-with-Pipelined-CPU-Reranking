# Activate a baseline environment created by scripts/install_baselines.sh:
#   source scripts/baseline_env.sh faiss
#   source scripts/baseline_env.sh cuvs
# The environments bring their own CUDA libraries, so do not also source env.sh.
_name="${1:?usage: source scripts/baseline_env.sh faiss|cuvs}"
_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_project/scripts/module_init.sh" || return 1
module purge
module load conda/25.11.0
eval "$(conda shell.bash hook)"
conda activate "${ENV_ROOT:-$_project/envs}/$_name" || return 1
# Re-loading CARC's conda module during a nested activation can prepend its
# base bin after conda updates CONDA_PREFIX. Restore the selected interpreter
# explicitly; conda activate alone (even repeated) does not repair this order.
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r
python -c 'import os, sys; expected=os.path.realpath(sys.argv[1]); actual=os.path.realpath(sys.prefix); assert actual == expected, (actual, expected)' "$CONDA_PREFIX" || return 1
export OMP_PLACES=cores
export OMP_PROC_BIND=close
unset _name _project
