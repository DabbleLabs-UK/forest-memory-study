"""versions.py: compare the compact predictor with whichever scikit-learn is installed. Releases before 1.4 should
be refused."""
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
import common  # noqa: F401
from cforest import CompactForest

r = np.random.default_rng(0)
X = r.normal(size=(3000, 8)).astype(np.float32)
y = r.integers(0, 3, 3000)
z = X[:, 0] + r.normal(size=3000)
for M, t in ((RandomForestClassifier(20, random_state=0), y),
             (ExtraTreesClassifier(20, random_state=0, min_samples_leaf=3), y),
             (RandomForestClassifier(20, random_state=0, min_samples_leaf=3, class_weight='balanced'), y),
             (RandomForestRegressor(20, random_state=0), z)):
    M.fit(X, t)
    a = M.predict_proba(X) if hasattr(M, 'classes_') else M.predict(X)[:, None]
    try:
        b = CompactForest.from_sklearn(M).raw_predict(X)
        print('sklearn', sklearn.__version__, type(M).__name__, 'equal', np.array_equal(a, b))
    except ValueError as e:
        print('sklearn', sklearn.__version__, type(M).__name__, 'refused:', e)
