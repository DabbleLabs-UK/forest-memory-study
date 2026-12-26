"""fuzz_plain.py SECONDS START: the same random forests, run against the plain layout."""
import sys
import time
import common  # noqa: F401
import fuzz
from plain import Plain

fuzz.CompactForest = Plain
first = seed = int(sys.argv[2])
t, ok = time.time(), 0
while time.time() - t < float(sys.argv[1]):
    ok += fuzz.one(seed)[0] == 'ok'
    seed += 1
print('plain fuzz seeds', first, '..', seed, 'ok', ok)
