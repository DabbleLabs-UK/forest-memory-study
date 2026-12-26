#!/bin/bash
# run.sh STEP: reproduce the article. Linux (WSL2 used), x86-64, gcc. Run the steps in this order.
#   setup     Python environments, data, C libraries
#   test      unit tests and two 60-second fuzz runs
#   models    train, convert and check the six large models          (needs up to about 12 GB of memory)
#   compiled  lean C for the three random forests, TL2cgen for two   (about 16 GB; an hour or more)
#   measure   memory, exactness and speed of every engine, to $FOREST_WORK/large.txt
# TREES=5 ./run.sh ... runs the same steps on 5-tree forests, to check that the scripts work.
set -e; cd "$(dirname "$0")"; . scripts/env.sh
RF="h7_synth_clf_rf h8_synth_reg_rf h2_power_rf"
ET="h7_synth_clf_et h8_synth_reg_et h2_power_et"
TL2="h8_synth_reg_rf h2_power_rf"   # not built for the 10-class forest
case $1 in
  setup) bash scripts/setup.sh ;;
  test)
    $PY scripts/test_cforest.py
    $PY scripts/fuzz_compact.py 60 0
    $PY scripts/fuzz_plain.py 60 0 ;;
  models)
    for m in $RF $ET; do $PY scripts/train.py $m; $PY scripts/convert.py $m; done ;;
  compiled)
    for m in $RF; do bash scripts/compiled.sh $m lean; done
    for m in $TL2; do bash scripts/compiled.sh $m tl2cgen ${JOBS:-7}; done ;;
  measure)
    for m in $RF $ET; do
      for e in sklearn treelite tl2cgen lean plain compact; do
        [ $e = lean ] && [ ! -f $W/lean_$m.so ] && continue
        [ $e = tl2cgen ] && [ ! -f $W/split_$m.so ] && continue
        v=$PY; [ $e = tl2cgen ] && v=$PYTL
        taskset -c 0 $v scripts/measure.py $e $m | tee -a $W/large.txt
      done
    done ;;
  *) sed -n 2,9p run.sh; exit 2 ;;
esac
