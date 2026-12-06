"""Full-rank prefix-only coordinate experiments; no dimension truncation."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
read,write,sha=ev.read,ev.write,ev.sha
DEV,CONF=ev.DEV,ev.CONF
METHODS=['pca','identity','haar']
MAIN=['pca']
EXCLUDES=[None,0,1,2,3,4]

def transform(values,origin,method):
    assert method in METHODS and origin>=576 and len(values)>=origin
    h=np.array(values[origin-576:origin],dtype=np.float64,order='C',copy=True)
    mean=h.mean(0)
    scale=np.maximum(h.std(0),1.)
    z=(h-mean)/scale
    if method=='pca':
        _,basis=np.linalg.eigh(z.T@z/len(z))
        basis=basis[:,::-1].copy()
        signs=np.sign(basis[np.argmax(abs(basis),axis=0),np.arange(217)])
        basis*=np.where(signs==0,1,signs)
    elif method=='haar':
        basis,r=np.linalg.qr(np.random.default_rng(42).normal(size=(217,217)))
        basis*=np.where(np.diag(r)>=0,1,-1)
    else:
        basis=np.eye(217)
    x=np.ascontiguousarray((z@basis).T,dtype=np.float32)
    return x,dict(mean=mean,scale=scale,basis=basis)

def invert(raw,state):
    assert raw.shape==(217,289) and np.isfinite(raw).all()
    return raw.T.astype(float)@state['basis'].T*state['scale']+state['mean']

def guard():
    reg=read(ROOT/'source_registration.json')
    for n,h in reg['sources'].items():
        assert sha(P/n)==h,n
    assert sha(ROOT/'protocol.json')==reg['protocol_sha256']
    ev.verify_baseline()
    return read(ROOT/'protocol.json')

def point(method,o):
    path=ROOT/f'runs/native/{method}/{o}.npy'
    meta=read(path.with_suffix('.json'))
    assert sha(path)==meta['sha256']
    raw=np.load(path,allow_pickle=False)
    assert raw.shape==(9,217,289) and np.isfinite(raw).all()
    sp=ROOT/f'runs/transforms/{method}/{o}.npz'
    assert sha(sp)==meta['transform_sha256']
    with np.load(sp,allow_pickle=False) as state:
        return np.maximum(invert(raw[4],state),0.)

def design(o,method,control=False):
    assert o in DEV,'Confirmation requires a separate frozen runner.'
    g=ev.load(ev.BASE/f'{o}.npy')
    if control:return g,g[...,None]
    joint_path=P/f'foundation_subspace_20261020/runs/native/joint/{o}.npy'
    spec=guard()
    assert sha(joint_path)==spec['joint_cache_sha256'][str(o)]
    joint=np.maximum(np.load(joint_path,allow_pickle=False)[4].T.astype(float),0.)
    d=np.clip(point(method,o)-joint,-.5*g,.5*g)
    return g,np.stack([d,g],-1)
