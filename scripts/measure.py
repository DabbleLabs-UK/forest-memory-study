"""measure.py ENGINE MODEL: in a fresh process, load one engine, report the growth in resident memory, equality with
scikit-learn, and speed. ENGINE: sklearn treelite tl2cgen lean plain compact. run.sh pins it to one core."""
import ctypes as C
import gc
import sys
import time
import numpy as np
from common import WORK, model_dir

eng, name = sys.argv[1:3]
d = model_dir(name)
X, E = np.load(d + 'X.npy'), np.load(d + 'E.npy')
ref, refE = np.load(d + 'pX.npy'), np.load(d + 'pE.npy')
p = lambda a: a.ctypes.data_as(C.c_void_p)


def status():
    return {line.split(':')[0]: int(line.split()[1]) * 1024 / 1e6 for line in open('/proc/self/status')
            if line.startswith(('VmRSS', 'RssAnon', 'RssFile'))}


if eng in ('compact', 'lean'):
    from cforest import CompactForest
elif eng == 'plain':
    from plain import Plain
elif eng == 'tl2cgen':
    import tl2cgen
elif eng == 'sklearn':
    import joblib
    import sklearn.ensemble
elif eng == 'treelite':
    import treelite
gc.collect()
before = status()
if eng == 'compact':
    f = CompactForest.load(d + 'packed.npz').raw_predict
elif eng == 'plain':
    f = Plain.load(d + 'plain.npz').raw_predict
elif eng == 'lean':
    with np.load(d + 'packed.npz') as z:
        cb, cboff, val = z['cb'], z['cboff'], z['values']
    L = C.CDLL(f'{WORK}/lean_{name}.so')

    def f(x):
        out = np.zeros((len(x), val.shape[1]))
        L.lean_predict(p(x), C.c_int64(len(x)), x.shape[1], p(cb), p(cboff), p(val), val.shape[1], p(out))
        return out
elif eng == 'tl2cgen':
    P = tl2cgen.Predictor(f'{WORK}/split_{name}.so', nthread=1)
    f = lambda x: P.predict(tl2cgen.DMatrix(np.ascontiguousarray(x, np.float64)))
elif eng == 'sklearn':
    M = joblib.load(d + 'model.joblib')
    M.n_jobs = 1
    f = getattr(M, 'predict_proba', M.predict)
else:
    tl = treelite.Model.deserialize(d + 'model.tl')
    f = lambda x: treelite.gtil.predict(tl, x, nthread=1)
first = np.asarray(f(X))
after = status()
same = lambda a, b: np.array_equal(np.asarray(a).reshape(len(b), -1), b.reshape(len(b), -1))
exact = same(first, ref) and same(f(E), refE)
batch, one = [], []
for _ in range(5):
    t = time.perf_counter()
    f(X)
    batch.append(time.perf_counter() - t)
for i in range(min(300, len(X))):
    t = time.perf_counter()
    f(X[i:i + 1])
    one.append(time.perf_counter() - t)
grew = {k: after[k] - before[k] for k in after}
print(f"{name:18s} {eng:9s} rss {grew['VmRSS']:7.1f} MB (anon {grew['RssAnon']:.1f} file {grew['RssFile']:.1f}) "
      f"exact {exact} batch {np.median(batch):.3f}s [{min(batch):.3f}-{max(batch):.3f}] "
      f"row {np.median(one) * 1e6:.0f}us", flush=True)
