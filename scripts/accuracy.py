"""accuracy.py DATASET: the default forest against smaller alternatives (one split, one seed, no tuning).
Needs the model DATASET_rf."""
import sys
import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from common import model_dir
from datasets import load, split

n = sys.argv[1]
X, y, kind = load(n)
a, b, c, d = split(X, y)
c, d = c[:20000], d[:20000]
ref, classes = np.load(model_dir(n + '_rf') + 'pX.npy'), np.unique(y)
if kind == 'clf':
    score = lambda p: 'acc %.4f' % accuracy_score(d, p)
    Forest, Boost = RandomForestClassifier, HistGradientBoostingClassifier
    print(n, 'default:', score(classes[ref.argmax(1)]), flush=True)
else:
    score = lambda p: 'R2 %.5f MAE %.4f' % (r2_score(d, p), mean_absolute_error(d, p))
    Forest, Boost = RandomForestRegressor, HistGradientBoostingRegressor
    print(n, 'default:', score(ref.ravel()), flush=True)
for leaf in (3, 10):
    M = Forest(100, random_state=1, n_jobs=4, min_samples_leaf=leaf).fit(a, b)
    print(n, 'min_samples_leaf', leaf, score(M.predict(c)), 'nodes', sum(e.tree_.node_count for e in M.estimators_),
          flush=True)
    del M
M = Boost(max_iter=300, random_state=1).fit(a, b)
print(n, 'HistGradientBoosting 300 iter', score(M.predict(c)), 'nodes',
      sum(len(t.nodes) for r in M._predictors for t in r), flush=True)
