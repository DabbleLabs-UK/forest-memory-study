#!/bin/bash
# versions.sh: versions.py under older scikit-learn releases (builds one environment for each).
set -e; . "$(dirname "$0")/env.sh"
export UV_CACHE_DIR=$W/uvcache UV_PYTHON_INSTALL_DIR=$W/uvpython
while read py sk np; do
  d=$W/v_$sk
  [ -d $d ] || { $W/venv/bin/uv -q venv --python $py $d; $W/venv/bin/uv -q pip install --python $d/bin/python scikit-learn==$sk numpy==$np; }
  $d/bin/python $S/versions.py
done <<L
3.11 1.2.2 1.26.4
3.12 1.3.2 1.26.4
3.12 1.4.2 2.0.2
3.12 1.7.2 2.2.6
L
$PY $S/versions.py
