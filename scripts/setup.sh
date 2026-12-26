#!/bin/bash
# setup.sh: two Python environments with pinned packages, the one downloaded dataset, and the three C libraries.
# Needs gcc, git, and python3 (3.12 used) with venv. Downloads from PyPI and GitHub.
set -e; . "$(dirname "$0")/env.sh"; mkdir -p $W/data $W/m
common="numpy==2.5.5 scipy==1.18.1 scikit-learn==1.10.0 joblib==1.6.0"
[ -d $W/venv ] || { python3 -m venv $W/venv; $W/venv/bin/pip -q install $common treelite==5.0.0 uv==0.14.0; }
[ -d $W/venv_tl ] || { python3 -m venv $W/venv_tl; $W/venv_tl/bin/pip -q install $common treelite==4.8.1 tl2cgen==1.0.0 ziglang==0.17.1; }
if [ ! -f $W/data/household_power_consumption.zip ]; then
  rm -rf $W/datasets-mirror
  git clone -q --filter=blob:none --no-checkout https://github.com/jbrownlee/Datasets $W/datasets-mirror
  git -C $W/datasets-mirror show d20fcb6:household_power_consumption.zip > $W/data/household_power_consumption.zip
fi
gcc -O3 -march=native -shared -fPIC -o $W/cforest.so $S/../src/cforest.c -lm
gcc -O3 -march=native -shared -fPIC -o $W/plain.so $S/plain.c
gcc -O2 -shared -fPIC -o $W/walk.so $S/walk.c -lm
echo "set up in $W"
