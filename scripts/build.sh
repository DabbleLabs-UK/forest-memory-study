#!/bin/bash
# build.sh DIR [JOBS]: compile every unit of DIR at -O1 and link DIR.so. Keeps finished objects, so it can resume.
set -e; D=$1; J=${2:-$(nproc)}
for f in $D/*.c; do [ -f ${f%.c}.o ] || echo $f; done |
  xargs -r -P $J -I{} sh -c 'f={}; gcc -O1 -foptimize-sibling-calls -fPIC -c -o ${f%.c}.tmp -x c $f && mv ${f%.c}.tmp ${f%.c}.o'
gcc -shared -o $D.so $D/*.o -lm
ls -l $D.so
