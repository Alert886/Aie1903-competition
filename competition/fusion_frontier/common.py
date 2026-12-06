"""Verified data/cache access shared by the new experiment families."""
from pathlib import Path
import os, sys, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'lstm_scratch'
ROBUST=ROOT.parent/'lstm_robust'
FORECAST=ROOT.parent/'forecast'
if not BASE.exists():
    BASE=Path('/root/aie1903_lstm_20261012')
    ROBUST=Path('/root/aie1903_lstm_robust_20261012')
    FORECAST=Path('/root/aie1903_chronos_lora_20261012/forecast')
sys.path.insert(0,str(BASE))
from lstm_lab.core import Data, Budget, metrics, decision, seasonal, sha, read_json, write_json, METRICS
REFERENCE=BASE/'runs/main/reference'
DEV=[720,864,1008]
CONFIRM=[576,1152,1439]
PLAN=read_json(ROOT/'protocol.json')

def cache(model,origin):
    manifest=read_json(REFERENCE/'manifest.json')
    p=REFERENCE/f'{model}_{origin}.npy'
    assert sha(p)==manifest['files'][p.name]
    a=np.load(p,allow_pickle=False)
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
    return a

def raw(origin):return .5*(cache('chronos',origin)+cache('timesfm',origin))

def enhanced(origin):
    path=ROOT/f'runs/reference/{origin}.npy'
    if path.exists():
        assert sha(path)==read_json(path.with_suffix('.json'))['sha256']
        return np.load(path)
    p=ROBUST/f'runs/enhanced/{origin}.npy'
    assert sha(p)==read_json(p.with_suffix('.json'))['prediction_sha256']
    return np.load(p)

def matured(history,origin):
    assert len(history)==origin
    records={}
    for past in [288,576,864,1152,1439]:
        if past>=origin:break
        for h in range(min(289,origin-past)):
            records[past+h]=(past,h)
    times=np.array(sorted(records))
    assert len(times)==len(set(times)) and max(times)<origin
    return times,records

def blend(base,pred,mode,weight):
    if mode=='arithmetic':return np.maximum((1-weight)*base+weight*pred,0)
    d=np.clip(np.log1p(pred)-np.log1p(base),-PLAN['log_delta_bound'],PLAN['log_delta_bound'])
    return np.maximum(np.expm1(np.log1p(base)+weight*d),0)

def evaluate(data,predictions,origins):
    folds=[]
    for o in origins:
        score=metrics(data.values[o:o+289],predictions[o]);ref=metrics(data.values[o:o+289],enhanced(o))
        folds.append({'origin':o,'score':score,'reference':ref,**decision(score,ref)})
    return {'folds':folds,'mean_ratio':float(np.mean([r['relative_mean'] for r in folds])),
            'worst_origin_ratio':max(r['relative_mean'] for r in folds),
            'strict_pass':all(r['passes'] for r in folds),'target_1pct':all(r['passes'] for r in folds) and np.mean([r['relative_mean'] for r in folds])<=.99}

def source_hash(files):return hashlib.sha256(''.join(f+sha(ROOT/f) for f in files).encode()).hexdigest()

def rank(r):return (not r['strict_pass'],r['mean_ratio'],r['worst_origin_ratio'])
