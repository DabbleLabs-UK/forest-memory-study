"""common.py: paths shared by the scripts. Everything built or downloaded lives in $FOREST_WORK (default: ../work)."""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
WORK = os.path.abspath(os.environ.get('FOREST_WORK', os.path.join(HERE, '..', 'work')))
os.environ.setdefault('CFOREST_SO', os.path.join(WORK, 'cforest.so'))
TREES = int(os.environ.get('TREES', 100))  # 100 reproduces the article; a small number is a quick check of the scripts


def model_dir(name):
    return os.path.join(WORK, 'm', name) + '/'
