"""Causal cross-sectional compositions and bounded mass-conserving restoration."""
from pathlib import Path
import os,sys,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'mechanism_round_20261020'))
import evaluation as ev
DEV=ev.DEV;CONF=ev.CONF;H=289;C=576;TOL=1e-8
G=ev.BASE;TARGET=ev.TARGET
MAIN=['raw_share','clr_share'];METHODS=MAIN+['raw_closure_control']
EXCLUDES=[None,0,1,2,3,4]
read,write=ev.read,ev.write
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def inputs(values,origin,method):
    assert method in MAIN and origin>=C
    past=np.ascontiguousarray(values[origin-C:origin],dtype=np.float64)
    assert past.shape==(C,217) and np.isfinite(past).all() and (past>=0).all()
    if method=='raw_share':
        z=(past+1.)/np.sum(past+1.,axis=1,keepdims=True)
    else:
        logs=np.log1p(past);z=logs-logs.mean(axis=1,keepdims=True)
    x=np.ascontiguousarray(z.T,dtype=np.float32)
    return x,dict(origin=origin,context=C,first_history_index=origin-C,last_history_index=origin-1,
        horizon=H,first_forecast_index=origin,last_forecast_index=origin+H-1,
        input_sha256=array_sha(x),input_shape=list(x.shape),method=method,
        pseudocount=1.,future_target_or_total_used=False)

def shares_from_native(native,method):
    assert native.shape==(9,217,H) and np.isfinite(native).all()
    z=native[4].T.astype(np.float64)
    if method=='clr_share':
        z=np.exp(z-z.max(axis=1,keepdims=True))
    else:
        z=np.maximum(z,1e-12)
    return z/z.sum(axis=1,keepdims=True)

def bounded_restore(g,shares):
    """KL-style scalar water filling: clip(k*share,.5g,1.5g), sum unchanged."""
    assert g.shape==shares.shape and g.ndim==2
    assert np.isfinite(g).all() and (g>=0).all() and np.isfinite(shares).all() and (shares>=0).all()
    s=np.maximum(shares,1e-12);s=s/s.sum(1,keepdims=True)
    lower=.5*g;upper=1.5*g;total=g.sum(1,keepdims=True)
    lo=(lower/s).min(1,keepdims=True);hi=(upper/s).max(1,keepdims=True)
    for _ in range(80):
        mid=(lo+hi)/2.;q=np.clip(mid*s,lower,upper)
        short=q.sum(1,keepdims=True)<total
        lo=np.where(short,mid,lo);hi=np.where(short,hi,mid)
    q=np.clip(((lo+hi)/2.)*s,lower,upper)
    np.testing.assert_allclose(q.sum(1),total[:,0],rtol=2e-14,atol=1e-8)
    return q

def native_path(method,origin):
    if method=='raw_closure_control':return P/'foundation_subspace_20261020/runs/native/joint'/f'{origin}.npy'
    return ROOT/'runs/native'/method/f'{origin}.npy'

def design(origin,method,control=False):
    g=ev.load(G/f'{origin}.npy')
    if control:return g,g[...,None]
    path=native_path(method,origin);meta=read(path.with_suffix('.json'))
    assert sha(path)==meta['sha256']
    q=np.load(path,allow_pickle=False)
    if method=='raw_closure_control':
        s=np.maximum(q[4].T.astype(np.float64),0.)+1.;s=s/s.sum(1,keepdims=True)
    else:s=shares_from_native(q,method)
    d=bounded_restore(g,s)-g
    return g,np.stack([d,g],-1)

def guard(checkpoint=False):
    protocol=read(ROOT/'protocol.json');reg=read(ROOT/'source_registration.json')
    assert sha(ROOT/'protocol.json')==reg['protocol_sha256']
    for name,h in reg['sources'].items():assert sha(P/name)==h,name
    for name,h in protocol['inputs'].items():assert sha(P/name)==h,name
    ev.verify_baseline();assert ev.Data().fingerprint==protocol['data']
    if checkpoint:
        for name,h in protocol['checkpoint']['files'].items():assert sha(P/name)==h,name
    return protocol
