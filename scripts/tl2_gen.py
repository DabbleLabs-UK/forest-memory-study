"""tl2_gen.py MODEL: write TL2cgen C code (one unit per tree, thresholds replaced by ranks). Needs venv_tl.
The largest model in the article needs about 16 GB of memory here."""
import sys
import joblib
import tl2cgen
import treelite
from common import WORK, model_dir

M = joblib.load(model_dir(sys.argv[1]) + 'model.joblib')
tl2cgen.generate_c_code(treelite.sklearn.import_model(M), f'{WORK}/gen_{sys.argv[1]}',
                        params={'parallel_comp': len(M.estimators_), 'quantize': 1})
