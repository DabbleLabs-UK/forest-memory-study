#!/bin/bash
# compile_one.sh MODEL: one unsplit TL2cgen unit (one tree) under gcc and clang at -O0, -O1, -Os, 60 s limit each,
# side by side. Run after "compiled.sh MODEL tl2cgen" has generated the code. Exit status 124 means timed out.
. "$(dirname "$0")/env.sh"; m=$1; mkdir -p $W/one
for cc in gcc clang; do for o in -O0 -O1 -Os; do (
  cmd=gcc; [ $cc = clang ] && cmd="$PYTL -m ziglang cc -target x86_64-linux-gnu -fno-sanitize=undefined"
  s=$(date +%s.%N)
  timeout 60 $cmd $o -fPIC -c -I$W/gen_$m -o $W/one/$m.$cc$o.o $W/gen_$m/tu0.c 2>$W/one/$m.$cc$o.log; r=$?
  printf '%s %s %s exit %s %.1fs\n' $m $cc $o $r $(echo "$(date +%s.%N)-$s" | bc)
) & done; done; wait
