"""Replay the joint30-target upgrade from saved parameters and cached inputs."""
from pathlib import Path
import importlib.util
import hashlib
import json
import numpy as np
from scipy.special import expit

LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])
H=289
ORIGINS=(336,625,861,1150,1439,1728)
PRIMARY=(861,1150,1439)
BASELINE_SOURCE=Path(__file__).resolve().parent.parent/'cell30_guarded_joint_ridge_20261106/fusion.py'
spec=importlib.util.spec_from_file_location('previous_guarded_fusion',BASELINE_SOURCE)
baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
METRICS=baseline.METRICS

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def verify_bundles(upgrade,previous):
    upgrade,previous=Path(upgrade),Path(previous)
    n_previous=baseline.verify_manifest(previous)
    with (previous/'manifest.json').open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    assert digest==read(upgrade/'metadata.json')['previous_manifest_sha256']
    entries=read(upgrade/'manifest.json')
    for name,entry in entries.items():
        path=upgrade/name
        assert path.resolve().is_relative_to(upgrade.resolve())
        with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        assert actual==entry['sha256'] and path.stat().st_size==entry['bytes'],name
    return dict(previous_files=n_previous,upgrade_files=len(entries))

def assert_past(model,origin,key):
    assert model['origin']==origin and all(s+H<=origin for s in model['prior'])
    assert model[key] is None or model[key]<origin

def quantile_mass():
    return np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1])

def tail_features(q,reference,prefix):
    w=quantile_mass();mean=np.sum(w[:,None,None]*q,axis=0)
    trimmed=q[[2,4,6,8,10,12,14,16,18]]
    trimw=np.diff(np.r_[0,(np.arange(1,9)/10+np.arange(2,10)/10)/2,1])
    trimmed_mean=np.sum(trimw[:,None,None]*trimmed,axis=0)
    flow=np.clip((reference-600000)/600000,0,1)
    p1m=np.sum(w[:,None,None]*(q>=1000000),axis=0)
    fields=np.stack([flow*np.clip((q[-1]-q[-2])/reference,0,5),
       flow*np.clip((mean-trimmed_mean)/reference,-2,5),flow*p1m,flow],-1)
    past=prefix[-288:];frequency=(past>2*np.maximum(np.median(past,axis=0),1)).mean(0)
    return np.concatenate([fields,fields*frequency[None,:,None]],axis=-1)

def design(reference,corrections,origin):
    low=1-expit(np.log(reference/300000)/.3)
    high=expit(np.log(reference/1000000)/.3)
    flow=np.stack([low,1-low-high,high],-1)
    phase=(origin+np.arange(H)-2)*2*np.pi/288
    night=(1+np.cos(phase))[:,None,None]/2
    gates=np.concatenate([flow*night,flow*(1-night)],-1)
    return (corrections[...,None]*gates[...,None,:]).reshape(H,30,18)

def teachers(upgrade,previous,origin,training_values):
    folder=Path(upgrade)/f'origins/{origin}';old=Path(previous)/f'origins/{origin}'
    reference=baseline.predict(previous,origin)
    q=np.load(folder/'native_joint_quantiles.npy')
    assert q.shape==(21,H,30) and np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
    b=np.load(old/'anchor.npy');frozen=np.load(old/'independent_frozen_quantiles.npy')[4]
    ridge=np.load(old/'ridge_prediction.npy')
    temporal_model=read(old/'temporal_parameters.json');assert_past(temporal_model,origin,'last_training_label')
    temporal=np.maximum(b*(1+temporal_model['cap']*np.tanh(np.load(old/'temporal_features.npy')@np.array(temporal_model['theta']))),1)
    flow=np.clip((b-600000)/600000,0,1)
    delta=.125*np.clip(q[10]-frozen,-.1*b,.1*b);delta*=np.where(delta<0,1-flow,1)
    ridge_delta=.5*np.clip(.05*flow*(ridge-b),-.02*b,.02*b)
    replacement=.9*np.maximum(b+delta+ridge_delta,1)+.1*temporal
    x=tail_features(q,reference,training_values[:origin]);heads={}
    for loss in ['mean','minimax']:
        model=read(folder/f'tail_parameters_{loss}.json');assert_past(model,origin,'max_label')
        heads[loss]=np.maximum(reference*(1+model['strength']*model['cap']*np.tanh(x@np.array(model['theta']))),1)
    corrections=np.stack([replacement-reference,heads['mean']-reference,heads['minimax']-reference],-1)
    return reference,design(reference,corrections,origin)

def predict(upgrade,previous,origin,training_values):
    reference,x=teachers(upgrade,previous,origin,training_values)
    model=read(Path(upgrade)/f'origins/{origin}/meta_parameters.json')
    assert_past(model,origin,'max_training_label')
    theta=np.array(model['theta']);assert theta.shape==(18,) and ((theta>=-1e-10)&(theta<=1+1e-10)).all()
    result=np.maximum(reference+x@theta,1)
    assert np.isfinite(result).all()
    return result
