"""Shared Cell 30 / Grid 273 protocol. No official submission calls."""
import os,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
TRACK=os.environ.get('TRACK','cell30')
assert TRACK in ['cell30','grid273']
CELLS=30 if TRACK=='cell30' else 273
THRESHOLDS=(3e5,1e6) if TRACK=='cell30' else (1e4,1e5)
KEYS=['MAE','RMSE','MAPE',f'MAPE_ge_{int(THRESHOLDS[0])}',f'MAPE_ge_{int(THRESHOLDS[1])}']
DEV=[720,864,1008];CHECK=[576,1152,1439];FINAL=1728;HORIZON=289
RUN=ROOT/'runs'/TRACK

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)

class Data:
    def __init__(self,track=TRACK):
        directory=ROOT/'data'/track;stem='cell_30' if track=='cell30' else 'grid'
        train=pd.read_csv(directory/f'{stem}_train.csv',parse_dates=['timestamp'])
        test=pd.read_csv(directory/f'{stem}_test.csv',parse_dates=['timestamp'])
        n=30 if track=='cell30' else 273;prefix='Cell' if track=='cell30' else 'Grid'
        self.columns=[f'{prefix}_{i:03}' for i in range(1,n+1)]
        assert train.columns.tolist()==test.columns.tolist()==['timestamp',*self.columns]
        self.timestamps=pd.DatetimeIndex(pd.concat([train.timestamp,test.timestamp]))
        assert self.timestamps.equals(pd.date_range('2024-11-30 23:50',periods=2017,freq='5min'))
        self.values=train[self.columns].to_numpy(dtype='float64')
        assert self.values.shape==(1728,n) and np.isfinite(self.values).all() and (self.values>=0).all()
        assert test[self.columns].isna().all().all()
        phase=(self.timestamps.hour*60+self.timestamps.minute).to_numpy()/1440
        self.clock=np.column_stack([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)]).astype('float32')
        self.fingerprint={f.name:sha(f) for f in directory.glob('*.csv')}

def metrics(y,p):
    y=np.asarray(y,dtype='float64');p=np.asarray(p,dtype='float64')
    assert y.shape==p.shape and y.size and np.isfinite(y).all() and np.isfinite(p).all()
    assert (y>=0).all() and (p>=0).all()
    e=abs(y-p);r={'MAE':float(e.mean()),'RMSE':float(np.sqrt((e*e).mean()))}
    for key,mask in [('MAPE',y>0),(KEYS[3],y>=THRESHOLDS[0]),(KEYS[4],y>=THRESHOLDS[1])]:
        r[key]=float(100*np.mean(e[mask]/y[mask])) if mask.any() else 0.
        r[key+'_n']=int(mask.sum())
    return r

def evaluate(data,o,p):return metrics(data.values[o:o+289],p)
def compare(scores,refs):
    a=np.array([[s[k]/max(r[k],1e-12) for k in KEYS] for s,r in zip(scores,refs)])
    return dict(gain_percent=float(100*(1-a.mean())),metric_wins=int((a.mean(0)<1).sum()),
        fold_wins=int((a.mean(1)<1).sum()),metric_gains=dict(zip(KEYS,(100*(1-a.mean(0))).tolist())),
        fold_gains=(100*(1-a.mean(1))).tolist(),worst_regression=float(100*(a.max()-1)))
def qualifies(r,n):return r['gain_percent']>0 and r['metric_wins']>=4 and r['fold_wins']>n/2 and r['worst_regression']<=2
def csv(data,p,path):
    assert p.shape==(289,len(data.columns)) and np.isfinite(p).all() and (p>=0).all()
    d=pd.DataFrame(p,columns=data.columns);d.insert(0,'timestamp',data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S'));d.to_csv(path,index=False,float_format='%.10f')

def seasonal(v,o,kind='geometric'):
    v=v[:o];a=[]
    for h in range(289):
        ix=np.arange(o+h-288,-1,-288);ix=ix[ix<o];assert len(ix)
        if kind=='naive':r=v[ix[0]]
        elif kind=='arithmetic':r=v[ix].mean(0)
        else:r=np.expm1(np.log1p(v[ix]).mean(0))
        a.append(r)
    return np.array(a)
