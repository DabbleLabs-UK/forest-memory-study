"""convert.py MODEL...: build the compact and plain forms of a trained model, check the compact one node by node,
and check both against scikit-learn's outputs."""
import sys
import time
import joblib
import numpy as np
from common import model_dir
from cforest import CompactForest
from plain import Plain
from verify import verify

for name in sys.argv[1:]:
    d = model_dir(name)
    M = joblib.load(d + 'model.joblib')
    cases = [(np.load(d + a), np.load(d + b)) for a, b in (('X.npy', 'pX.npy'), ('E.npy', 'pE.npy'))]
    same = lambda f: all(np.array_equal(np.asarray(f(x)).reshape(len(x), -1), ref.reshape(len(x), -1))
                         for x, ref in cases)
    t = time.time()
    F = CompactForest.from_sklearn(M)
    seconds = time.time() - t
    F.save(d + 'packed.npz')
    nodes = verify(M, F)
    assert all(same(lambda x, q=q: F.raw_predict(x, quantise=q)) for q in (False, True)), 'compact differs'
    print(name, 'compact: %d nodes checked, predictions equal, converted in %.1fs, arrays %.1f MB'
          % (nodes, seconds, F.nbytes / 1e6), flush=True)
    P = Plain.from_sklearn(M)
    P.save(d + 'plain.npz')
    assert same(P.raw_predict), 'plain differs'
    print(name, 'plain:   predictions equal, arrays %.1f MB' % (P.nbytes / 1e6), flush=True)
