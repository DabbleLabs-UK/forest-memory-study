#!/bin/bash
# sanitize.sh SECONDS START: both fuzzers against libraries built with AddressSanitizer and UBSan.
set -e; . "$(dirname "$0")/env.sh"
F="-O1 -g -march=native -fsanitize=address,undefined -fno-sanitize-recover=all -shared -fPIC"
gcc $F -o $W/cforest_san.so $S/../src/cforest.c -lm
gcc $F -o $W/plain_san.so $S/plain.c
export CFOREST_SO=$W/cforest_san.so PLAIN_SO=$W/plain_san.so ASAN_OPTIONS=detect_leaks=0
export LD_PRELOAD=$(gcc -print-file-name=libasan.so)
$PY $S/fuzz_compact.py $1 $2
$PY $S/fuzz_plain.py $1 $2
