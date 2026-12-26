"""rows.py: rows that probe the forest's thresholds, and scikit-learn's reference output."""
import numpy as np


def edge_rows(model, Xt, n=5000, seed=7, nan=False):
    """rows with one feature set to a forest threshold (floored float32), to the next float32 above, or NaN"""
    rng = np.random.default_rng(seed)
    trees = [e.tree_ for e in model.estimators_]
    pairs = []
    for _ in range(n):
        t = trees[rng.integers(len(trees))]
        inner = np.flatnonzero(t.children_left >= 0)
        u = inner[rng.integers(len(inner))] if len(inner) else 0
        pairs.append((t.feature[u] if len(inner) else 0, t.threshold[u] if len(inner) else 0.0))
    E = np.ascontiguousarray(Xt[rng.integers(len(Xt), size=n)], np.float32).copy()
    for i, (f, th) in enumerate(pairs):
        v = np.float32(th)
        if v > th:
            v = np.nextafter(v, np.float32(-np.inf))
        r = i % (3 if nan else 2)
        v = np.clip(v, -np.finfo(np.float32).max, np.finfo(np.float32).max)  # split on missingness has t = inf
        E[i, f] = v if r == 0 else (min(np.nextafter(v, np.float32(np.inf)), np.finfo(np.float32).max) if r == 1 else np.nan)
    return E


def sk_raw(model, X):
    return model.predict_proba(X) if hasattr(model, 'predict_proba') else model.predict(X)[:, None]
