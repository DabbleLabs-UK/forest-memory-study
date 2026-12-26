"""cforest.py: convert a fitted scikit-learn RandomForest / ExtraTrees model into the compact form of cforest.c and
predict with identical output. Save/load as a single .npz of plain arrays.

Build first (Linux, gcc):  gcc -O3 -march=native -shared -fPIC -o cforest.so cforest.c -lm
Use:  F = CompactForest.from_sklearn(model); F.raw_predict(X)  # predict_proba, or predict as one column
Load only files you created yourself: the C code does not bounds-check a damaged or hostile .npz."""
import ctypes as C
import math
import os
import numpy as np
import sklearn

_lib = None
QUANT_RATIO = 0.5


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(os.environ.get('CFOREST_SO', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cforest.so')))
        _lib.emit_tree.restype = C.c_int64
        _lib.emit_packed.restype = C.c_int64
    return _lib


def _p(a):
    if not a.flags.c_contiguous:  # C code indexes these as plain arrays
        raise ValueError('array is not contiguous')
    return a.ctypes.data_as(C.c_void_p)


class _Distinct:
    """Sorted distinct items and their counts, fed in chunks; memory stays near the size of the result."""

    def __init__(self):
        self.items, self.counts, self.pending, self.n_pending = None, None, [], 0

    def add(self, arr):
        u, c = np.unique(arr, return_counts=True)
        self.pending.append((u, c))
        self.n_pending += len(u)
        if self.n_pending > max(1 << 20, 0 if self.items is None else len(self.items)):
            self._merge()

    def _merge(self):
        if not self.pending:
            return
        head = [] if self.items is None else [(self.items, self.counts)]
        parts = head + self.pending
        items = np.concatenate([p[0] for p in parts])
        counts = np.concatenate([p[1] for p in parts])
        self.items, inv = np.unique(items, return_inverse=True)
        self.counts = np.bincount(inv.ravel(), weights=counts, minlength=len(self.items)).astype(np.int64)
        self.pending, self.n_pending = [], 0

    def result(self):
        self._merge()
        return self.items, self.counts


class CompactForest:
    FIELDS = ('nodes', 'roots', 'cb', 'cboff', 'values', 'meta')

    def __init__(self, **arrays):
        self.__dict__.update(arrays)

    @property
    def nbytes(self):
        return sum(getattr(self, k).nbytes for k in self.FIELDS)

    @classmethod
    def from_sklearn(cls, model, layout='packed', max_payload_bits=28):
        """max_payload_bits below 28 wastes feature bits on purpose; tests use it to reach the overflow paths."""
        kinds = ('RandomForestClassifier', 'RandomForestRegressor', 'ExtraTreesClassifier', 'ExtraTreesRegressor')
        if type(model).__name__ not in kinds:
            raise ValueError(f'unsupported model type {type(model).__name__}')
        trees = [e.tree_ for e in model.estimators_]
        # before scikit-learn 1.4 classifier leaves held weighted counts, which would be summed here as if fractions
        if tuple(int(v) for v in sklearn.__version__.split('.')[:2]) < (1, 4):
            raise ValueError('scikit-learn 1.4 or newer is required')
        if hasattr(model, 'n_classes_') and model.n_outputs_ == 1:  # an older model loaded into a newer release
            for t in trees:
                sums = t.value[t.children_left < 0, 0].sum(axis=1)
                if np.abs(sums - 1).max() > 1e-6:
                    raise ValueError('leaf values are not class fractions: model trained before scikit-learn 1.4?')
        for t in trees:  # categorical splits (scikit-learn 1.10) route by bitset, which this format lacks
            rec = t.__getstate__()['nodes']
            if 'split_kind' in rec.dtype.names and rec['split_kind'][t.children_left >= 0].any():
                raise ValueError('categorical splits are not supported')
        if model.n_outputs_ != 1:
            raise ValueError('multi-output not supported')
        is_clf = hasattr(model, 'n_classes_')
        ncls = int(model.n_classes_) if is_clf else 1
        nf = int(model.n_features_in_)
        # leaf rows are compared bit for bit (integers sort much faster than raw bytes with one value per leaf)
        row_type = np.int64 if ncls == 1 else np.dtype((np.void, 8 * ncls))

        def keys_and_leaves(t):
            """(feature, threshold) sort key per internal node; value row per leaf."""
            inner = t.children_left >= 0
            thr = t.threshold[inner]
            thr32 = thr.astype(np.float32)
            over = thr32.astype(np.float64) > thr
            thr32[over] = np.nextafter(thr32[over], np.float32(-np.inf))
            bits = (thr32 + np.float32(0)).view(np.uint32)  # adding 0 turns -0.0 into 0.0
            bits = np.where(bits >> 31, ~bits, bits | np.uint32(0x80000000))  # unsigned order = float order
            keys = (t.feature[inner].astype(np.uint64) << np.uint64(32)) | bits.astype(np.uint64)
            rows = np.ascontiguousarray(t.value[~inner, 0, :ncls]).view(row_type).ravel()
            return inner, keys, rows

        # pass 1, one tree at a time: the distinct thresholds, and the distinct leaf values with their counts
        key_set, val_set = _Distinct(), _Distinct()
        for t in trees:
            _, keys, rows = keys_and_leaves(t)
            key_set.add(keys)
            val_set.add(rows)
        keys_all, _ = key_set.result()
        uniq, counts = val_set.result()

        cbf = (keys_all >> np.uint64(32)).astype(np.int64)
        bits = keys_all.astype(np.uint32)
        cb = np.where(bits >> 31, bits & np.uint32(0x7fffffff), ~bits).astype(np.uint32).view(np.float32)
        cboff = np.searchsorted(cbf, np.arange(nf + 1)).astype(np.int64)
        longest = int(np.max(np.diff(cboff))) if len(cb) else 1
        fbits = max(1, math.ceil(math.log2(max(nf, 2))))
        cbits = max(1, math.ceil(math.log2(max(longest, 2))))
        if fbits + cbits > 28:
            raise ValueError(f'feature and threshold bits {fbits}+{cbits} exceed 28')
        fbits = max(fbits, 28 - cbits - max_payload_bits)

        by_freq = np.argsort(-counts, kind='stable')  # common values get small codes
        renum = np.empty(len(uniq), np.int64)
        renum[by_freq] = np.arange(len(uniq))
        values = np.frombuffer(uniq[by_freq].tobytes(), np.float64).reshape(-1, ncls).copy()
        wide = len(uniq) > 65536
        pack16 = not wide
        if layout not in ('packed', 'fixed'):
            raise ValueError(layout)

        # pass 2, one tree at a time: encode
        L = lib()
        roots = np.zeros(len(trees), np.int64)
        parts, emitted_values = [], []
        base = 0
        next_code = C.c_int64(0)
        root = C.c_int64(0)
        for k, t in enumerate(trees):
            n = int(t.node_count)
            inner, keys, rows = keys_and_leaves(t)
            left = t.children_left.astype(np.int64)
            right = t.children_right.astype(np.int64)
            feature = t.feature.astype(np.int64)
            # sklearn returns this one as a strided view into its node records: copy it
            nanleft = np.ascontiguousarray(t.missing_go_to_left, np.uint8)
            code = np.zeros(n, np.uint32)
            code[inner] = (np.searchsorted(keys_all, keys) - cboff[feature[inner]]).astype(np.uint32)
            leafcode = np.zeros(n, np.int64)
            leafcode[~inner] = renum[np.searchsorted(uniq, rows)]
            args = (C.c_int64(n), _p(left), _p(right), _p(feature), _p(code), _p(nanleft), _p(leafcode),
                    C.c_int(fbits))
            if layout == 'packed':
                words = L.emit_packed(*args, C.c_int(cbits), C.c_int(int(wide)), None, C.c_int64(0), C.byref(root))
                part = np.zeros(words, np.uint32)
                L.emit_packed(*args, C.c_int(cbits), C.c_int(int(wide)), _p(part), C.c_int64(0), C.byref(root))
            else:  # 8 bytes per internal node
                part = np.zeros((int(inner.sum()), 2), np.uint32)
                start = next_code.value
                slots = np.zeros(1 if pack16 else n - len(part), np.int64)
                # the C code indexes the slot list by the running code, so hand it a pointer shifted back by `start`
                slot_ptr = C.c_void_p(slots.ctypes.data - 8 * start)
                L.emit_tree(*args, C.c_int(int(pack16)), _p(part), C.c_int64(0), C.byref(root), C.byref(next_code),
                            slot_ptr, C.c_int64(0))
                if not pack16:  # values in emission order, so the two codes of a leaf pair are consecutive
                    emitted_values.append(t.value[slots[:next_code.value - start], 0, :ncls].copy())
            roots[k] = base + root.value if root.value >= 0 else root.value
            base += len(part)
            parts.append(part)
        nodes = np.concatenate(parts)
        if layout == 'fixed' and len(nodes) >= 2 ** 32:
            raise ValueError('too many nodes')
        del parts
        if layout == 'fixed' and not pack16:
            values = np.concatenate(emitted_values)
        flag = int(wide) if layout == 'packed' else int(pack16)
        meta = np.array([ncls, fbits, cbits, flag, nf, int(is_clf), int(layout == 'packed')], np.int64)
        return cls(nodes=nodes, roots=roots, cb=cb, cboff=cboff, values=values, meta=meta)

    def _quantise_pays(self, rows):
        """Rank-converting a row costs a binary search per feature; it saves one table load per node visited."""
        if 'search_cost' in self.__dict__:
            return self.search_cost
        sizes = np.diff(self.cboff)
        search = float(np.sum(np.ceil(np.log2(sizes[sizes > 0] + 1))))
        depth = math.log2(max(2.0, self.nodes.nbytes / 4 / max(1, len(self.roots))))
        self.search_cost = search < QUANT_RATIO * len(self.roots) * depth
        return self.search_cost

    def raw_predict(self, X, quantise=None):
        """Mean leaf value per row: predict_proba for classifiers, predict for regressors (as a column)."""
        ncls, fbits, cbits, flag, nf, _, packed = (int(v) for v in self.meta)
        X = np.ascontiguousarray(X, np.float32)
        if X.ndim != 2 or X.shape[1] != nf:
            raise ValueError('bad input shape')
        if np.isinf(X).any():  # scikit-learn refuses infinities too
            raise ValueError('input contains infinity')
        out = np.zeros((len(X), ncls), np.float64)
        (lib().predict_packed if packed else lib().predict)(_p(self.nodes), _p(self.roots), C.c_int64(len(self.roots)), _p(self.cb), _p(self.cboff),
                      _p(self.values), C.c_int(ncls), C.c_int(fbits), C.c_int(cbits), C.c_int(flag), _p(X),
                      C.c_int64(len(X)), C.c_int(nf), _p(out), C.c_int(int(self._quantise_pays(len(X)) if quantise is None else quantise)))
        return out

    def save(self, path):
        np.savez(path, **{k: getattr(self, k) for k in self.FIELDS})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{k: z[k] for k in cls.FIELDS})
