"""fuzz.py [SECONDS] [START]: random forests with random settings; both layouts and both lookup modes must equal
scikit-learn bit for bit. Stops at the first difference and prints the seed."""
import os, sys, tempfile, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
import common  # noqa: F401  (sets the library path)
from cforest import CompactForest
from rows import edge_rows, sk_raw
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor


def one(seed):
    rng = np.random.default_rng(seed)
    pick = lambda *v: v[rng.integers(len(v))]
    n, f = int(pick(2, 5, 40, 300, 2000, 8000)), int(pick(1, 2, 7, 33, 200))
    X = rng.normal(size=(n, f)).astype(np.float32)
    style = pick('normal', 'few values', 'mixed scales', 'adjacent floats', 'huge')
    if style == 'few values':
        X = rng.integers(-3, 4, size=(n, f)).astype(np.float32)
    elif style == 'mixed scales':
        X = (X * np.float32(10.0) ** rng.integers(-40, 30, size=f)).astype(np.float32)
    elif style == 'adjacent floats':  # neighbouring float32 values: the hardest case for flooring thresholds
        base = np.float32(pick(1.0, -1.0, 1e-40, 12345.678))
        steps = [base]
        for _ in range(6):
            steps.append(np.nextafter(steps[-1], np.float32(np.inf)))
        X = np.array(steps, np.float32)[rng.integers(7, size=(n, f))]
    elif style == 'huge':
        X = (X * np.float32(1e38)).clip(-3.4e38, 3.4e38).astype(np.float32)
    nan_frac = pick(0.0, 0.0, 0.1, 0.6)
    Xfit = X.copy()
    if nan_frac:
        Xfit[rng.random(X.shape) < nan_frac] = np.nan
    cls = pick(RandomForestClassifier, ExtraTreesClassifier, RandomForestRegressor, ExtraTreesRegressor)
    clf = 'Classifier' in cls.__name__
    kw = dict(n_estimators=int(pick(1, 3, 17, 60)), random_state=int(rng.integers(1 << 30)),
              max_depth=pick(None, None, 1, 3, 12), min_samples_leaf=int(pick(1, 1, 2, 9)),
              max_features=pick('sqrt', 1.0, 1), max_leaf_nodes=pick(None, None, 2, 9, 200),
              ccp_alpha=pick(0.0, 0.0, 0.0, 0.002), bootstrap=pick(True, False))
    if clf:
        ncls = int(pick(1, 2, 2, 3, 12, 80))
        y = rng.integers(ncls, size=n)
        if rng.random() < 0.3:
            y = (y + 5) * 3  # labels that are not 0..C-1
        kw['criterion'] = pick('gini', 'entropy')
        kw['class_weight'] = pick(None, 'balanced')
    else:
        y = pick(rng.normal(size=n), rng.integers(3, size=n) * 1.0, rng.normal(size=n) * 1e200,
                 X[:, 0].astype(float))
    if not clf and nan_frac == 0 and rng.random() < 0.2 and kw['max_depth'] != 1:
        kw['monotonic_cst'] = rng.integers(-1, 2, size=f)
    weights = rng.random(n) + 0.01 if rng.random() < 0.3 else None
    try:
        M = cls(**kw).fit(Xfit, y, sample_weight=weights)
    except ValueError as e:
        return 'skipped', str(e)[:80]
    Xp = X.copy()
    if rng.random() < 0.3 and nan_frac:
        Xp[rng.random(X.shape) < 0.3] = np.nan
    else:
        Xp = Xfit.copy()
    try:
        sk_raw(M, Xp[:1])
    except ValueError as e:
        return 'skipped', str(e)[:80]
    rows = [Xp[:1500]]
    if any(e.tree_.node_count > 1 for e in M.estimators_):
        rows.append(edge_rows(M, Xfit, n=1500, seed=seed, nan=bool(np.isnan(Xfit).any())))
    for layout in ('packed', 'fixed'):
        F = CompactForest.from_sklearn(M, layout, max_payload_bits=int(pick(28, 28, 0, 3)))
        if rng.random() < 0.1:
            path = os.path.join(tempfile.gettempdir(), f'cf_fuzz_{os.getpid()}.npz')
            F.save(path)
            F = CompactForest.load(path)
            os.remove(path)
        for R in rows:
            R = np.ascontiguousarray(R, np.float32)
            want = sk_raw(M, R)
            for q in (False, True):
                got = F.raw_predict(R, quantise=q)
                assert np.array_equal(want, got, equal_nan=True), (seed, layout, q, style, cls.__name__, kw,
                                                                   float(np.nanmax(np.abs(want - got))))
    return 'ok', ''


if __name__ == '__main__':
    budget, seed = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0, int(sys.argv[2]) if len(sys.argv) > 2 else 0
    t, counts, why = time.time(), {'ok': 0, 'skipped': 0}, {}
    while time.time() - t < budget:
        status, msg = one(seed)
        counts[status] += 1
        if msg:
            why[msg] = why.get(msg, 0) + 1
        seed += 1
    print('seeds', seed, counts, 'skip reasons', why)
