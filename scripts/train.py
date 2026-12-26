"""train.py MODEL...: MODEL is DATASET_rf or DATASET_et. Train, save the model, test rows, threshold rows and
scikit-learn's outputs, and export to treelite. The default 100 trees need several GB of memory for the larger ones."""
import os
import sys
import joblib
import numpy as np
import treelite
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from common import TREES, model_dir
from datasets import load, split
from rows import edge_rows, sk_raw

for name in sys.argv[1:]:
    data, kind = name.rsplit('_', 1)
    X, y, task = load(data)
    Xtr, ytr, Xte, _ = split(X, y)
    cls = {('rf', 'clf'): RandomForestClassifier, ('rf', 'reg'): RandomForestRegressor,
           ('et', 'clf'): ExtraTreesClassifier, ('et', 'reg'): ExtraTreesRegressor}[(kind, task)]
    M = cls(n_estimators=TREES, random_state=1, n_jobs=-1).fit(Xtr, ytr)
    M.n_jobs = 1
    d = model_dir(name)
    os.makedirs(d, exist_ok=True)
    Xt = np.ascontiguousarray(Xte[:20000], np.float32)
    E = edge_rows(M, Xt)
    np.save(d + 'X.npy', Xt), np.save(d + 'E.npy', E)
    np.save(d + 'pX.npy', sk_raw(M, Xt)), np.save(d + 'pE.npy', sk_raw(M, E))
    joblib.dump(M, d + 'model.joblib')
    treelite.sklearn.import_model(M).serialize(d + 'model.tl')
    print(name, 'trees', TREES, 'nodes', sum(e.tree_.node_count for e in M.estimators_), flush=True)
