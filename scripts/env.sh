# env.sh: sourced by the shell scripts
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export FOREST_WORK=$(realpath -m "${FOREST_WORK:-$S/../work}") OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
W=$FOREST_WORK
PY=$W/venv/bin/python
PYTL=$W/venv_tl/bin/python
case "$W" in *[[:space:]]*) echo "FOREST_WORK must not contain spaces: $W" >&2; exit 1;; esac
