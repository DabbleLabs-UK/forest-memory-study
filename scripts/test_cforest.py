"""test_cforest.py: exact equality with scikit-learn on small synthetic data for every code path of cforest.
Run with plain python (no pytest needed); exits non-zero on the first mismatch."""
import os, sys, tempfile, warnings
import numpy as np
import sklearn
warnings.filterwarnings('ignore')
import common  # noqa: F401  (sets the library path)
from cforest import CompactForest
from rows import edge_rows, sk_raw
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor


def check(label, M, X, nan=False, expect_pack16=None, layout=None):
    if layout is None:
        for lay in ('packed', 'fixed'):
            check(label, M, X, nan, expect_pack16, lay)
        return
    M.n_jobs = 1
    F = CompactForest.from_sklearn(M, layout)
    path = os.path.join(tempfile.gettempdir(), 'cf_test.npz')
    F.save(path)
    G = CompactForest.load(path)
    os.remove(path)
    X = np.ascontiguousarray(X, np.float32)
    for rows in (X, edge_rows(M, X, n=4000, nan=nan), X[:1], X[:0]):
        if len(rows) == 0:
            assert G.raw_predict(rows).shape[0] == 0, label
            continue
        a = sk_raw(M, rows)
        for q in (False, True):
            b = G.raw_predict(rows, quantise=q)
            assert np.array_equal(a, b), (label, len(rows), q, float(np.abs(a - b).max()))
    if expect_pack16 is not None and layout == 'fixed':
        assert int(G.meta[3]) == int(expect_pack16), (label, 'pack16', int(G.meta[3]))
    print('ok', label, layout, 'bytes/sklearn node %.2f' % (G.nodes.nbytes / sum(e.tree_.node_count for e in M.estimators_)))


rng = np.random.default_rng(1)
X = rng.normal(size=(3000, 8)).astype(np.float32)
X[:, 3] = rng.integers(0, 5, 3000)
y2 = (X[:, 0] + X[:, 1] * X[:, 3] + rng.normal(size=3000) > 0).astype(int)
y7 = rng.integers(0, 7, 3000)
yr = X[:, 0] * 3 + np.sin(X[:, 1]) + rng.normal(size=3000) * 0.1

check('rf binary', RandomForestClassifier(30, random_state=0).fit(X, y2), X, expect_pack16=True)
check('rf 7-class', RandomForestClassifier(30, random_state=0).fit(X, y7), X)
check('rf regression', RandomForestRegressor(200, min_samples_leaf=2, random_state=0).fit(X, yr), X, expect_pack16=False)
check('et binary', ExtraTreesClassifier(30, random_state=0).fit(X, y2), X)
check('et regression', ExtraTreesRegressor(200, min_samples_leaf=2, random_state=0).fit(X, yr), X, expect_pack16=False)
check('rf shallow weighted', RandomForestClassifier(20, max_depth=3, min_samples_leaf=7, class_weight='balanced',
                                                    random_state=0).fit(X, y7), X)
check('stumps', RandomForestClassifier(10, max_depth=1, random_state=0).fit(X, y2), X)
check('single-leaf trees', RandomForestClassifier(10, random_state=0).fit(X[:50], np.zeros(50, int)), X)
check('some single-leaf trees', RandomForestClassifier(40, random_state=0).fit(X[:6], [0, 0, 0, 0, 0, 1]), X)
check('constant regression', RandomForestRegressor(5, random_state=0).fit(X[:20], np.ones(20)), X)
check('one feature', RandomForestRegressor(10, random_state=0).fit(X[:, :1], yr), X[:, :1])

Xn = X.copy()
Xn[rng.random(X.shape) < 0.15] = np.nan
check('rf missing', RandomForestClassifier(30, random_state=0).fit(Xn, y2), Xn, nan=True)
check('rf missing regression', RandomForestRegressor(200, min_samples_leaf=2, random_state=0).fit(Xn, yr), Xn, nan=True, expect_pack16=False)
check('missing only at predict time', RandomForestClassifier(30, random_state=0).fit(X, y2), Xn, nan=True)

Xi = X.copy()
Xi[rng.random(X.shape) < 0.02] = np.float32(3e38)
Xi[rng.random(X.shape) < 0.02] = np.float32(-3e38)
check('huge values', RandomForestClassifier(20, random_state=0).fit(Xi, y2), Xi)
# overflow paths: force 0..4 payload bits, then more than 65536 distinct leaf codes (two-word leaf pairs)
def check_payload(label, M, X, bits):
    M.n_jobs = 1
    X = np.ascontiguousarray(X, np.float32)
    F = CompactForest.from_sklearn(M, max_payload_bits=bits)
    assert 28 - int(F.meta[1]) - int(F.meta[2]) == bits, (label, bits)
    for rows in (X, edge_rows(M, X, n=4000)):
        a = sk_raw(M, rows)
        for q in (False, True):
            b = F.raw_predict(rows, quantise=q)
            assert np.array_equal(a, b), (label, bits, q, float(np.abs(a - b).max()))
    print('ok', label, 'payload bits', bits, 'codes', len(F.values), 'wide', int(F.meta[3]),
          'bytes/sklearn node %.2f' % (F.nodes.nbytes / sum(e.tree_.node_count for e in M.estimators_)))


M7 = RandomForestClassifier(30, random_state=0).fit(X, y7)
M300 = RandomForestClassifier(10, random_state=0).fit(X, rng.integers(0, 300, 3000))
for bits in (0, 1, 2, 3, 4):
    check_payload('7-class', M7, X, bits)
    check_payload('300-class', M300, X, bits)
W = rng.normal(size=(90000, 6)).astype(np.float32)
yw = W[:, 0] + W[:, 1] * W[:, 2] + rng.normal(size=90000)
MW = ExtraTreesRegressor(4, random_state=0).fit(W, yw)
check('more than 65536 codes', MW, W[:3000])
for bits in (0, 2):
    check_payload('wide regression', MW, W[:3000], bits)

for bad in (RandomForestClassifier(5, random_state=0, categorical_features=[3]).fit(X, (X[:, 3] % 2).astype(int)),
            RandomForestClassifier(5, random_state=0).fit(X, np.stack([y2, y7], 1))):
    try:
        CompactForest.from_sklearn(bad)
    except ValueError as e:
        print('ok rejected:', e)
    else:
        raise AssertionError('unsupported model was accepted')
# leaf values as weighted counts (scikit-learn before 1.4), and an old installed release, are refused
old = RandomForestClassifier(5, random_state=0).fit(X, y2)
old.estimators_[3].tree_.value[:] *= 7
real_version = sklearn.__version__
for label, M, version in (('count leaves', old, real_version), ('old release', M7, '1.3.2')):
    sklearn.__version__ = version
    try:
        CompactForest.from_sklearn(M)
    except ValueError as e:
        print('ok rejected:', label, e)
    else:
        raise AssertionError(label + ' was accepted')
    finally:
        sklearn.__version__ = real_version
print('all ok')
