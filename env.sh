# The Python that setup.sh made, or your own: set PATHOLOGY_PYTHON.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PATHOLOGY_PYTHON:-$ROOT/env/python/bin/python3}"
[ -x "$(command -v "$PY")" ] || { echo "No Python at $PY. Run: bash slurm.sh setup"; exit 1; }
export PYTHONNOUSERSITE=1
[ ! -f "$ROOT/.hf_token" ] || export HF_TOKEN="$(cat "$ROOT/.hf_token")"
