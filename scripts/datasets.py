"""datasets.py: the three datasets behind the large models. load(name) -> (X float64, y, 'clf' or 'reg')."""
import io
import os
import zipfile
import numpy as np
from common import WORK


def h2_power():
    with zipfile.ZipFile(os.path.join(WORK, 'data', 'household_power_consumption.zip')) as z:
        name = next(n for n in z.namelist() if n.endswith('.txt'))
        lines = io.TextIOWrapper(z.open(name)).read().split('\n')[1:]
    rows = []
    for ln in lines:
        p = ln.split(';')
        if len(p) < 9 or '?' in p[2:]:
            continue
        d, m, yr = p[0].split('/')
        hh, mm, _ = p[1].split(':')
        rows.append([int(d), int(m), int(yr), int(hh) * 60 + int(mm)] + [float(v) for v in p[2:9]])
    a = np.array(rows, float)
    a = a[np.random.default_rng(10).choice(len(a), 300_000, replace=False)]
    y = a[:, 4]  # Global_active_power
    X = np.delete(a, 4, axis=1)
    return X, y, 'reg'


def h7_synth_clf():
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100_000, n_features=40, n_informative=20, n_redundant=5, n_classes=10,
                               n_clusters_per_class=2, random_state=11)
    return X, y, 'clf'


def h8_synth_reg():
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(n_samples=100_000, n_features=20, noise=1.0, random_state=12)
    return X, y, 'reg'


HELD = {'h2_power': h2_power, 'h7_synth_clf': h7_synth_clf, 'h8_synth_reg': h8_synth_reg}


def load(name):
    return HELD[name]()


def split(X, y):
    idx = np.random.default_rng(0).permutation(len(y))
    n = int(len(y) * 0.8)
    return X[idx[:n]], y[idx[:n]], X[idx[n:]], y[idx[n:]]
