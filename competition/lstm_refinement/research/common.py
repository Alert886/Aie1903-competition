from pathlib import Path
import os
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('AIE1903_BASE_PROJECT',str(ROOT.parent/'lstm_scratch')))
if not BASE.exists() and Path('/root/aie1903_lstm_20261012').exists():
    BASE=Path('/root/aie1903_lstm_20261012')
sys.path.insert(0,str(BASE))
from lstm_lab.core import Data, DEV, AUDIT, FINAL, HORIZON, METRICS, Budget, metrics, seasonal, decision, write_json, read_json, sha
from lstm_lab.engine import seed_all, sync

REFERENCE=BASE/'runs/main/reference'
BUDGET=BASE/'runs/main/budget.json'

def code_hash():
    files=sorted((ROOT/'research').glob('*.py'))
    return hashlib.sha256(''.join(p.name+sha(p) for p in files).encode()).hexdigest()

def reference(data,origin):
    import numpy as np
    manifest=read_json(REFERENCE/'manifest.json')
    if manifest['data']!=data.fingerprint: raise ValueError('Reference data mismatch')
    path=REFERENCE/f'fusion_{origin}.npy'
    if sha(path)!=manifest['files'][path.name]: raise ValueError('Reference cache changed')
    return metrics(data.values[origin:origin+HORIZON],np.load(path))

PREVIOUS=Path(os.environ.get('AIE1903_PREVIOUS_PROJECT',str(ROOT.parent/'lstm_research')))
if not PREVIOUS.exists() and Path('/root/aie1903_lstm_research_20261012').exists():
    PREVIOUS=Path('/root/aie1903_lstm_research_20261012')
