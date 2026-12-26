"""fuzz_compact.py SECONDS START: fuzz.py plus the node-by-node check of every packed conversion."""
import sys
import time
import common  # noqa: F401
import cforest
import fuzz
from verify import verify

real = cforest.CompactForest.from_sklearn.__func__
checked = [0]


def with_check(cls, M, layout='packed', max_payload_bits=28):
    F = real(cls, M, layout, max_payload_bits)
    if layout == 'packed':
        verify(M, F)
        checked[0] += 1
    return F


cforest.CompactForest.from_sklearn = classmethod(with_check)
first = seed = int(sys.argv[2])
t, ok = time.time(), 0
while time.time() - t < float(sys.argv[1]):
    ok += fuzz.one(seed)[0] == 'ok'
    seed += 1
print('compact fuzz seeds', first, '..', seed, 'ok', ok, 'structures checked', checked[0])
