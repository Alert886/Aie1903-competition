"""Portable replay of the saved Cell30 guarded fusion parameters."""
from pathlib import Path
import hashlib
import json
import numpy as np

METRICS=('MAE','RMSE','MAPE','MAPE_ge_300000','MAPE_ge_1000000')
PRIMARY=(861,1150,1439)
ORIGINS=(336,625,861,1150,1439,1728)
H=289

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def verify_manifest(bundle):
    bundle=Path(bundle)
    entries=read(bundle/'manifest.json')
    for name,entry in entries.items():
        path=bundle/name
        if not path.resolve().is_relative_to(bundle.resolve()):
            raise ValueError('Manifest path escapes bundle')
        with path.open('rb') as stream:
            digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if path.stat().st_size!=entry['bytes'] or digest!=entry['sha256']:
            raise ValueError('Bundle hash mismatch: '+name)
    return len(entries)

def metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or not np.isfinite(p).all() or (p<0).any():
        raise ValueError('Invalid metric inputs')
    e=np.abs(p-y)
    masks=[y>0,y>=300000,y>=1000000]
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in masks]])

def ridge_from_parameters(prefix,parameters):
    history=np.log1p(np.maximum(np.asarray(prefix,float),0))
    coef=np.array(parameters['coef']);intercept=np.array(parameters['intercept'])
    result=np.empty((H,30))
    for cell in range(30):
        series=list(history[:,cell])
        for h in range(H):
            x=np.array([series[-1],series[-2],series[-288]])
            value=float(x@coef[cell]+intercept[cell])
            series.append(value);result[h,cell]=max(np.expm1(value),0)
    return result

def predict(bundle,origin=1728):
    folder=Path(bundle)/'origins'/str(origin)
    b=np.load(folder/'anchor.npy')
    x=np.load(folder/'temporal_features.npy')
    model=read(folder/'temporal_parameters.json')
    if model['origin']!=origin or any(s+H>origin for s in model['prior']):
        raise ValueError('Training labels must finish before forecast origin')
    if model['last_training_label'] is not None and model['last_training_label']>=origin:
        raise ValueError('Future training label detected')
    theta=np.array(model['theta'])
    if x.shape!=(H,30,27) or theta.shape!=(27,) or b.shape!=(H,30):
        raise ValueError('Unexpected fusion dimensions')
    temporal=np.maximum(b*(1+model['cap']*np.tanh(x@theta)),1)
    frozen=np.load(folder/'independent_frozen_quantiles.npy')[4]
    if origin==336:
        joint=np.load(folder/'frozen_quantiles.npy')[4]
    else:
        joint=np.mean([np.load(folder/f'adapted_s{s}_quantiles.npy')[4] for s in [42,1903]],axis=0)
    ridge=np.load(folder/'ridge_prediction.npy')
    flow=np.clip((b-600000)/600000,0,1)
    innovation=.125*np.clip(joint-frozen,-.1*b,.1*b)
    innovation*=np.where(innovation<0,1-flow,1)
    ridge_delta=.5*np.clip(.05*flow*(ridge-b),-.02*b,.02*b)
    core=np.maximum(b+innovation+ridge_delta,1)
    result=.9*core+.1*temporal
    if not np.isfinite(result).all() or (result<1).any():
        raise ValueError('Invalid fused prediction')
    return result
