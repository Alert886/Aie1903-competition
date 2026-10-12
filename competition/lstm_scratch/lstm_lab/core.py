from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd

HORIZON = 289
PERIOD = 288
DEV = [720, 864, 1008]
AUDIT = 1439
FINAL = 1728
METRICS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(os.environ.get('AIE1903_DATA_DIR',str(ROOT/'data' if (ROOT/'data').exists() else ROOT.parent/'forecast'/'data')))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def code_hash():
    files = sorted(ROOT.rglob('*.py'))
    return hashlib.sha256(''.join(str(p.relative_to(ROOT)) + sha(p) for p in files
                                 if 'runs' not in p.parts and '.venv' not in p.parts).encode()).hexdigest()

def environment():
    import torch
    return dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                pandas=pd.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                code_sha256=code_hash())

class Data:
    def __init__(self, directory=DEFAULT_DATA):
        self.directory = Path(directory)
        self.train_path = self.directory / 'cell_217_train.csv'
        self.test_path = self.directory / 'cell_217_test.csv'
        train = pd.read_csv(self.train_path, parse_dates=['timestamp'])
        test = pd.read_csv(self.test_path, parse_dates=['timestamp'])
        self.columns = [f'Cell_{i:03}' for i in range(1, 218)]
        if train.columns.tolist() != ['timestamp', *self.columns] or test.columns.tolist() != train.columns.tolist():
            raise ValueError('Expected timestamp, Cell_001 ... Cell_217 in exactly that order')
        ts = pd.DatetimeIndex(pd.concat([train.timestamp, test.timestamp], ignore_index=True))
        if len(train) != FINAL or len(test) != HORIZON or not ts.equals(pd.date_range('2024-11-30 23:00', periods=2017, freq='5min')):
            raise ValueError('Wrong time grid or row counts')
        self.values = train[self.columns].to_numpy(dtype=np.float64)
        if not np.isfinite(self.values).all() or (self.values < 1).any() or not test[self.columns].isna().all().all():
            raise ValueError('Invalid train counts or test contains labels')
        self.timestamps = ts
        phase = (ts.hour.to_numpy() * 12 + ts.minute.to_numpy() / 5) / PERIOD
        self.clock = np.column_stack([np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)]).astype('float32')
        self.fingerprint = {'train_sha256': sha(self.train_path), 'test_sha256': sha(self.test_path), 'columns': self.columns}

def metrics(y, p):
    y, p = np.asarray(y, dtype=np.float64), np.asarray(p, dtype=np.float64)
    if y.shape != p.shape or y.size == 0 or not np.isfinite(y).all() or not np.isfinite(p).all() or (y <= 0).any() or (p < 0).any():
        raise ValueError('Bad metric inputs (predictions must already be nonnegative)')
    err = np.abs(p-y)
    out = dict(MAE=float(err.mean()), RMSE=float(np.sqrt(np.mean(err**2))), MAPE=float(100*np.mean(err/y)))
    for k, t in [('M3', 3e5), ('M6', 1e6)]:
        mask = y >= t
        out[k] = float(100*np.mean(err[mask]/y[mask])) if mask.any() else None
        out[k+'_n'] = int(mask.sum())
    return out

def ratios(score, reference):
    if any(score[k] is None or not reference[k] or reference[k] <= 0 for k in METRICS):
        raise ValueError('All five metrics require nonempty populations and positive reference errors')
    return np.array([score[k]/reference[k] for k in METRICS])

def decision(score, reference):
    r = ratios(score, reference)
    return dict(relative_mean=float(r.mean()), worst_ratio=float(r.max()), wins=int((r<1).sum()),
                passes=bool(r.mean()<1 and (r<1).sum()>=3 and r.max()<=1.02))

def seasonal(history, origin, how='geometric', horizon=HORIZON):
    # Only history[:origin] is ever visible, including for the 289th step.
    history = np.asarray(history)[:origin]
    if len(history) != origin or origin < PERIOD: raise ValueError('At least one observed day required')
    out = np.empty((horizon, history.shape[1]), dtype=np.float64)
    for h in range(horizon):
        indexes = np.arange(origin+h-PERIOD, -1, -PERIOD)
        indexes = indexes[indexes < origin]
        if not len(indexes): raise ValueError('No available same-clock history')
        block = history[indexes]
        out[h] = block[0] if how=='naive' else np.exp(np.log(block).mean(axis=0))
    return out

class BudgetExceeded(RuntimeError): pass

class Budget:
    """Sequential-run wall reservation: interrupted work remains charged, never silently free."""
    CAPS = {'verify':2, 'baseline':4, 'search':24, 'stability':12, 'final':6}
    def __init__(self, path, stage, reserve_seconds=120):
        self.path, self.stage, self.reserve = Path(path), stage, reserve_seconds
        self.lock = self.path.with_suffix('.lock')
        self.active = False
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        self.state = read_json(self.path) if self.path.exists() else {'charged_seconds':{}, 'events':[]}
        self.reserved = 0.; self.start = time.monotonic(); self.active = True
        try: self.check()
        except BaseException:
            self.active=False; os.close(self.fd); self.lock.unlink(); raise
        return self
    def check(self):
        elapsed = time.monotonic()-self.start
        if elapsed+30 <= self.reserved: return
        add = max(self.reserve, elapsed+30-self.reserved)
        charged = self.state['charged_seconds']
        if sum(charged.values())+add > 48*3600 or charged.get(self.stage,0)+add > self.CAPS[self.stage]*3600:
            raise BudgetExceeded(f'{self.stage} budget exhausted; finished checkpoints remain available')
        charged[self.stage] = charged.get(self.stage,0)+add; self.reserved += add
        write_json(self.path, self.state)
    def __exit__(self, typ, value, tb):
        elapsed = time.monotonic()-self.start
        self.state['charged_seconds'][self.stage] += elapsed-self.reserved
        self.state['events'].append({'stage':self.stage, 'seconds':elapsed, 'finished':typ is None, 'time':time.time()})
        write_json(self.path, self.state)
        os.close(self.fd); self.lock.unlink(); self.active=False

def diagnostics(y, p):
    chunks = [slice(0,96), slice(96,192), slice(192,289)]
    return {'per_cell':[metrics(y[:,c],p[:,c]) for c in range(y.shape[1])],
            'horizon_chunks':[metrics(y[s],p[s]) for s in chunks],
            'peak_ge_1e6':metrics(y[y>=1e6],p[y>=1e6]) if (y>=1e6).any() else None}
