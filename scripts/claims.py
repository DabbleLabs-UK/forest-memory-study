"""claims.py threads|wide: two statements in the article that the main measurements do not cover.
threads: scikit-learn's own regression output with n_jobs=3 against n_jobs=1 (needs the model h8_synth_reg_rf).
wide: a large model with many features and one dominant continuous one, which the compact form refuses."""
import sys
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from common import model_dir
from cforest import CompactForest

if sys.argv[1] == 'threads':
    d = model_dir('h8_synth_reg_rf')
    M, X, ref = joblib.load(d + 'model.joblib'), np.load(d + 'X.npy'), np.load(d + 'pX.npy').ravel()
    M.n_jobs = 3
    for i in range(3):
        p = M.predict(X)
        print('n_jobs=3 run', i, 'rows differing from n_jobs=1:', int((p != ref).sum()), 'of', len(ref),
              'max %.2g' % np.abs(p - ref).max())
else:
    r = np.random.default_rng(0)
    X = np.zeros((20000, 1000), np.float32)
    X[:, 0] = r.normal(size=20000)
    X[:, 1:] = r.random((20000, 999)) < 0.002
    y = np.sin(3 * X[:, 0]) + r.normal(size=20000)
    M = ExtraTreesRegressor(110, random_state=0, n_jobs=3, max_features=0.3).fit(X, y)
    n = sum(e.tree_.node_count for e in M.estimators_)
    try:
        CompactForest.from_sklearn(M)
        print('wide model accepted, nodes', n)
    except ValueError as e:
        print('wide model refused, nodes', n, 'scikit-learn arrays about %.0f MB:' % (n * 104 / 1e6), e)
