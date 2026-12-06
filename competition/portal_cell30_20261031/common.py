from pathlib import Path
import os,json,hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
HORIZON = 289
KEYS = ['MAE', 'RMSE', 'MAPE', 'M3', 'M6']
DEV = [720, 864, 1008]
CHECK = [576, 1152, 1439]
FINAL = 1728

class Data:
    def __init__(self):
        train = pd.read_csv(ROOT/'data/cell_30_train.csv', parse_dates=['timestamp'])
        test = pd.read_csv(ROOT/'data/cell_30_test.csv', parse_dates=['timestamp'])
        self.columns = [f'Cell_{i:03}' for i in range(1,31)]
        assert train.columns.tolist() == test.columns.tolist() == ['timestamp', *self.columns]
        assert len(train) == 1728 and len(test) == 289
        self.timestamps = pd.DatetimeIndex(pd.concat([train.timestamp, test.timestamp]))
        assert self.timestamps.equals(pd.date_range('2024-11-30 23:50', periods=2017, freq='5min'))
        self.values = train[self.columns].to_numpy(dtype='float64')
        assert np.isfinite(self.values).all() and (self.values > 0).all()
        assert test[self.columns].isna().all().all()
        phase = (self.timestamps.hour*60+self.timestamps.minute).to_numpy()/1440
        self.clock = np.column_stack([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)]).astype('float32')
        self.fingerprint = {p.name:sha(p) for p in (ROOT/'data').glob('*.csv')}

def score(data, origin, pred):
    return metrics(data.values[origin:origin+289],pred)

def relative(scores, refs):
    r = np.array([[s[k]/b[k] for k in KEYS] for s,b in zip(scores,refs)])
    return {'gain_percent':float(100*(1-r.mean())),
            'metric_gains_percent':dict(zip(KEYS,(100*(1-r.mean(0))).tolist())),
            'metric_wins':int((r.mean(0)<1).sum()),
            'fold_wins':int((r.mean(1)<1).sum()),
            'fold_gains_percent':(100*(1-r.mean(1))).tolist(),
            'worst_metric_regression_percent':float(100*(r.max()-1))}

def export_csv(data, prediction, path):
    assert prediction.shape == (289,30) and np.isfinite(prediction).all() and (prediction>=0).all()
    out=pd.DataFrame(prediction,columns=data.columns)
    out.insert(0,'timestamp',data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S'))
    out.to_csv(path,index=False,float_format='%.10f')
    read=pd.read_csv(path)
    assert read.shape==(289,31) and read.columns.tolist()==['timestamp',*data.columns]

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
