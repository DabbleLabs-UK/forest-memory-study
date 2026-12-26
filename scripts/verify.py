"""verify.py: verify(model, compact) walks every node of the compact form next to scikit-learn's own arrays."""
import ctypes as C
import os
import numpy as np
from common import WORK

_lib = None


def verify(M, F):
    global _lib
    if _lib is None:
        _lib = C.CDLL(os.path.join(WORK, 'walk.so'))
        _lib.walk.restype = C.c_int64
    p = lambda a: a.ctypes.data_as(C.c_void_p)
    ncls, fb, cbt, wide, _, _, packed = map(int, F.meta)
    assert packed
    words = nodes = 0
    for k, e in enumerate(M.estimators_):
        t = e.tree_
        a = lambda x, d: np.array(x, d, order='C')
        args = (a(t.children_left, np.int64), a(t.children_right, np.int64), a(t.feature, np.int64),
                a(t.threshold, np.float64), a(t.missing_go_to_left, np.uint8), a(t.value, np.float64))
        used, seen = C.c_int64(), C.c_int64()
        rc = _lib.walk(*map(p, args), C.c_int64(args[5].shape[2]), p(F.nodes), C.c_int64(int(F.roots[k])), p(F.cb),
                       p(F.cboff), p(F.values), ncls, fb, cbt, wide, C.byref(used), C.byref(seen))
        assert rc == 0, (k, 'error', rc)
        assert seen.value == t.node_count, (k, seen.value, t.node_count)
        words += used.value
        nodes += seen.value
    assert words == len(F.nodes), (words, len(F.nodes))
    return nodes
