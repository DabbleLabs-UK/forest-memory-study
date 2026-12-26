#!/bin/bash
# compiled.sh MODEL lean|tl2cgen [JOBS]: generate and build the compiled form of a converted random forest.
# For the largest model: TL2cgen needs about 16 GB to generate and about 40 minutes at 7 jobs to compile.
set -e; . "$(dirname "$0")/env.sh"; m=$1; J=${3:-$(nproc)}
case $2 in
  lean)
    $PY $S/lean.py $m
    bash $S/build.sh $W/lean_$m $J ;;
  tl2cgen)
    [ -f $W/gen_$m/recipe.json ] || $PYTL $S/tl2_gen.py $m
    mkdir -p $W/split_$m
    for f in $W/gen_$m/tu*.c; do python3 $S/split.py $f $W/split_$m/$(basename $f) 200; done
    cp $W/gen_$m/{header.h,main.c,quantize.c} $W/split_$m/
    bash $S/build.sh $W/split_$m $J ;;
  *) echo "lean or tl2cgen" >&2; exit 2 ;;
esac
