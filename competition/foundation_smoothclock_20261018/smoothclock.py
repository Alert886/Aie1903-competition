"""Causal moving-average input at the original five-minute clock."""
from pathlib import Path
import os, sys, json, hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent; P=ROOT.parent
sys.path.insert(0,str(P/'innovation_20261018'))
import common as c
import diagnostics as pre
G=P/'temporal_round_20261018/runs/joint_final/distribution_balanced_exclude_none'
TOL=1e-8; EXCLUDES=[None,0,1,2,3,4]; OBJECTIVES=['mean','balanced']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,value):
    assert not Path(p).exists(),str(p)
    c.write_json(p,value)
def configs():return [dict(name=f'raw_ma{k}',width=k) for k in [1,3,6,12]]
def array(folder,origin):
    a=np.load(folder/f'{origin}.npy',allow_pickle=False).astype(np.float64)
    assert a.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
    return a
def inputs(values,origin,config):
    x,info=pre.prepare(values,origin,config['width'])
    assert x.dtype==np.float32 and x.flags.c_contiguous and x.shape[0]==217
    return x,dict(**info,origin=origin,input_shape=list(x.shape),horizon=289,
                  input_sha256=hashlib.sha256(x.tobytes()).hexdigest())
def point(native):
    assert native.shape==(9,217,289) and np.isfinite(native).all()
    return np.maximum(native[4].T.astype(np.float64),0.)
def direction(past,anchor,forecast,width):
    assert len(past)>=width-1 and anchor.shape==forecast.shape==(289,217)
    d=pre.delta(np.asarray(past,dtype=np.float64),anchor,forecast,width)
    assert np.isfinite(d).all() and (d>=-.5*anchor).all() and (d<=.5*anchor).all()
    return d
def guard(checkpoint=False):
    protocol=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json')
    assert reg['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert protocol['data']==c.Data().fingerprint
    for field in ['source_sha256','development_input_sha256']:
        for p,h in reg[field].items():assert c.sha(P/p)==h,p
    if checkpoint:
        for p,h in protocol['checkpoint']['files'].items():
            assert c.sha(P/protocol['checkpoint']['local_directory']/p)==h,p
    return protocol,reg
def release():
    f=read(ROOT/'runs/frozen.json');r=read(ROOT/'confirmation_release.json')
    assert f['selected'] and r['parent_authorized'] is True
    assert r['frozen_sha256']==c.sha(ROOT/'runs/frozen.json')
    assert f['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert f['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    gp=P/r['global_frozen_path'];assert c.sha(gp)==r['global_frozen_sha256']
    return f
def expert(name,origin):
    if origin not in c.DEV:release()
    cfg=next(v for v in configs() if v['name']==name)
    path=ROOT/'runs/forecasts'/name/f'{origin}.npy';meta=read(path.with_suffix('.json'))
    assert meta['sha256']==c.sha(path)
    assert meta['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert meta['source_registration_sha256']==c.sha(ROOT/'source_registration.json')
    assert meta['native_sha256']==c.sha(P/meta['native_path'])
    assert meta['config']==cfg
    return array(path.parent,origin),cfg['width']
def design(origin,name,calibration=False):
    g=array(G,origin)
    if calibration:return g,g[...,None]
    q,k=expert(name,origin)
    # Only the visible historical prefix participates in forecast filtering.
    past=c.Data().values[:origin]
    return g,np.stack([direction(past,g,q,k),g],axis=-1)
