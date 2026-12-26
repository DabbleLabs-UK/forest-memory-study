"""plain.py: the plain layout (plain.c), 12 bytes per internal node. Study code: it does not check its input."""
import ctypes as C
import os
import numpy as np
from common import WORK

_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(os.environ.get('PLAIN_SO', os.path.join(WORK, 'plain.so')))
        _lib.emit12.restype = C.c_int64
    return _lib


def _p(a):
    return a.ctypes.data_as(C.c_void_p)


class Plain:
    def __init__(self, **arrays):
        self.__dict__.update(arrays)

    @property
    def nbytes(self):
        return self.nd.nbytes + self.val.nbytes

    @classmethod
    def from_sklearn(cls, M, layout=None, max_payload_bits=None):  # the last two let fuzz.py drive this class
        L = lib()
        trees = [e.tree_ for e in M.estimators_]
        ncls = int(getattr(M, 'n_classes_', 1))
        row = np.dtype((np.void, 8 * ncls))
        rows = [np.ascontiguousarray(t.value[t.children_left < 0, 0, :]).view(row).ravel() for t in trees]
        uniq = np.unique(np.concatenate([np.unique(r) for r in rows]))
        inner = sum(int((t.children_left >= 0).sum()) for t in trees)
        nd = np.zeros((max(1, inner), 3), np.uint32)
        roots = np.zeros(len(trees), np.int64)
        base = 0
        for k, t in enumerate(trees):
            leaf = t.children_left < 0
            code = np.zeros(t.node_count, np.int64)
            code[leaf] = np.searchsorted(uniq, rows[k])
            thr = t.threshold.astype(np.float32)
            over = thr.astype(float) > t.threshold
            thr[over] = np.nextafter(thr[over], np.float32(-np.inf))
            a = lambda x, d: np.array(x, d, order='C')
            args = (a(t.children_left, np.int64), a(t.children_right, np.int64), a(t.feature, np.int64),
                    a(thr, np.float32), a(t.missing_go_to_left, np.uint8), code)
            n = L.emit12(*map(_p, args), _p(nd), C.c_int64(base), C.c_int64(t.node_count))
            roots[k] = base if n else -(code[0] + 1)
            base += n
        return cls(nd=nd, roots=roots, val=np.frombuffer(uniq.tobytes(), float).reshape(-1, ncls).copy())

    def raw_predict(self, X, quantise=None):
        X = np.ascontiguousarray(X, np.float32)
        out = np.zeros((len(X), self.val.shape[1]))
        lib().pred12(_p(self.nd), _p(self.roots), C.c_int64(len(self.roots)), _p(self.val), self.val.shape[1], _p(X),
                     C.c_int64(len(X)), X.shape[1], _p(out))
        return out

    def save(self, path):
        np.savez(path, nd=self.nd, roots=self.roots, val=self.val)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(nd=z['nd'], roots=z['roots'], val=z['val'])
