"""New experiments reference the immutable previous best, never the older weaker baseline."""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np

ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent/'fusion_frontier'
sys.path.insert(0,str(PARENT))
from common import Data, metrics, decision, METRICS, DEV, CONFIRM, sha, read_json, write_json, Budget, BASE, ROBUST, raw, enhanced


def current(origin):
    path=PARENT/f'runs/final_models/{origin}/candidate.npy'
    registration=read_json(ROOT/'protocol.json')
    assert sha(path)==registration['baseline_sha256'][str(origin)]
    return np.load(path,allow_pickle=False)


def evaluate(predictions,origins=DEV):
    data=Data(); rows=[]
    for origin in origins:
        y=data.values[origin:origin+289]
        m=metrics(y,predictions[origin]);r=metrics(y,current(origin))
        result=decision(m,r)
        result['passes']=bool(result['relative_mean']<1 and result['wins']>=4 and result['worst_ratio']<=1.02)
        rows.append({'origin':origin,'metrics':m,'reference':r,**result})
    return {'folds':rows,'mean_ratio':float(np.mean([x['relative_mean'] for x in rows])),
            'worst_fold':max(x['relative_mean'] for x in rows),'strict_pass':all(x['passes'] for x in rows)}


def rank(row):
    return (not row['strict_pass'],row['mean_ratio'],row['worst_fold'])


def save_predictions(folder,predictions):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for origin,p in predictions.items():
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
        np.save(folder/f'{origin}.npy',p)
