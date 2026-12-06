"""Bounded conditional PIT recalibration of a frozen nine-quantile distribution."""
from pathlib import Path
import os,sys,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
sys.dont_write_bytecode=True
import numpy as np
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;OLD=P/'fusion_race_20261020'
sys.path.insert(0,str(P/'innovation_round_20261020'));import evaluation as ev
G=ev.BASE;DEV=ev.DEV;CONF=ev.CONF;H=289;C=256;K=60;TOL=1e-8
MAIN=['local_median','local_mape']
METHODS=MAIN+['global_median','global_mape','shuffled_median','shuffled_mape']
EXCLUDES=[None,0,1,2,3,4]
PRIOR=np.linspace(.1,.9,99)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p);assert not p.exists(),str(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def memory_origins(o):return list(range(256,o-H+1,64))
def guard():
    p=read(ROOT/'protocol.json');s=read(ROOT/'source_registration.json')
    assert sha(ROOT/'protocol.json')==s['protocol_sha256']
    for n,h in s['sources'].items():assert sha(P/n)==h,n
    for n,h in p['inputs'].items():assert sha(P/n)==h,n
    ev.verify_baseline();assert ev.Data().fingerprint==p['data']
    return p,s
def native(o):
    path=OLD/'runs/native'/f'{o}.npy';m=read(path.with_suffix('.json'))
    assert sha(path)==m['sha256'] and m['protocol_sha256']==sha(OLD/'protocol.json')
    assert m['source_registration_sha256']==sha(OLD/'source_registration.json')
    z=np.load(path,allow_pickle=False).astype(float);assert z.shape==(9,217,H)
    # Fixed physical support >=1, matching positive count targets. Sorting repairs crossings.
    return np.sort(np.maximum(z,1.),axis=0)
def pit(q,y):
    """Finite central CDF interpolation; equal-value quantiles receive their midrank."""
    assert q.shape[0]==9 and q.shape[1:]==y.shape
    less=np.sum(q<y[None],axis=0);equal=np.sum(q==y[None],axis=0)
    lo=np.clip(less-1,0,7);hi=lo+1
    a=np.take_along_axis(q,lo[None],axis=0)[0];b=np.take_along_axis(q,hi[None],axis=0)[0]
    delta=np.divide(y-a,b-a,out=np.zeros_like(y),where=b>a)
    u=(lo+1)*.1+.1*delta
    u=np.where(less==0,.1,np.where(less==9,.9,u))
    u=np.where(equal>0,.1*(less+1+(equal-1)/2),u)
    return np.clip(u,.1,.9)
def inverse(q,u):
    """q:[9,H], u:[samples,H]; piecewise linear quantiles on [.1,.9]."""
    z=np.clip((u-.1)*10,0,8);lo=np.minimum(z.astype(int),7);f=z-lo
    h=np.arange(q.shape[1])[None,:]
    return np.maximum(q[lo,h]*(1-f)+q[lo+1,h]*f,1.)
def point(values,weights,mape=False):
    """Lower weighted median, with identical decision code for prior/calibrated."""
    assert np.isfinite(values).all() and (values>=1).all()
    w=np.broadcast_to(weights,values.shape).copy()
    if mape:w/=values
    order=np.argsort(values,axis=0,kind='stable')
    v=np.take_along_axis(values,order,axis=0);w=np.take_along_axis(w,order,axis=0)
    cumulative=np.cumsum(w,axis=0);target=.5*cumulative[-1]
    ix=np.argmax(cumulative>=target[None],axis=0)
    return v[ix,np.arange(values.shape[1])]
def inverse_multiplicity(event):
    weights=np.empty(event.shape,dtype=float)
    for h in range(event.shape[1]):
        _,ix,count=np.unique(event[:,h],return_inverse=True,return_counts=True)
        weights[:,h]=1./count[ix]
    return weights
def library(o,values):
    us=[];events=[];origins=[];cells=[]
    for m in memory_origins(o):
        assert m+H-1<o and len(values)>=o
        q=native(m);u=pit(q,values[m:m+H].T)
        ix=(o-m+np.arange(H))%288
        us.append(u[:,ix]);events.append((m+ix[None,:])*217+np.arange(217)[:,None])
        origins.extend([m]*217);cells.extend(range(217))
    return np.concatenate(us),np.concatenate(events),np.array(origins),np.array(cells)
def build(o,values=None,persist=False):
    values=ev.Data().values if values is None else values
    u,events,origins,cells=library(o,values);q=native(o)
    trace=read(OLD/'runs/neighbors'/f'{o}.json')
    lookup={(int(m),int(c)):i for i,(m,c) in enumerate(zip(origins,cells))}
    chosen=np.array([[lookup[(n['origin'],n['cell'])] for n in row['neighbors']] for row in trace['main']])
    assert chosen.shape==(217,60)
    shuffle=np.random.default_rng(42+o).permutation(len(origins))
    out={name:np.empty((H,217)) for name in METHODS};base={name:np.empty((H,217)) for name in ['median','mape']}
    local_u=[];local_w=[];summaries=[];global_weights=inverse_multiplicity(events);global_weights/=global_weights.sum(0)
    for c in range(217):
        prior_values=inverse(q[:,c],np.broadcast_to(PRIOR[:,None],(99,H)))
        prior_weight=np.full((99,H),1/99)
        for decision in base:base[decision][:,c]=point(prior_values,prior_weight,decision=='mape')
        for mode in ['local','global','shuffled']:
            ids=chosen[c] if mode=='local' else (shuffle[chosen[c]] if mode=='shuffled' else np.arange(len(origins)))
            weights=global_weights.copy() if mode=='global' else inverse_multiplicity(events[ids]);weights/=weights.sum(0)
            mapped=inverse(q[:,c],u[ids])
            samples=np.concatenate([prior_values,mapped]);mass=np.concatenate([.5*prior_weight,.5*weights])
            for decision in base:out[f'{mode}_{decision}'][:,c]=point(samples,mass,decision=='mape')
            if mode=='local':
                local_u.append(u[ids]);local_w.append(weights)
                summaries.append(dict(cell=c,neighbor_origin=origins[ids].tolist(),neighbor_cell=cells[ids].tolist(),
                    unique_events_by_h=[int(len(np.unique(events[ids,h]))) for h in range(H)]))
    if persist:
        for name,arr in {**out,**{f'prior_{k}':v for k,v in base.items()}}.items():
            path=ROOT/'runs/experts'/name/f'{o}.npy';assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True);np.save(path,arr)
        path=ROOT/'runs/calibration'/f'{o}.npz';path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,pit=np.array(local_u),mass=np.array(local_w),neighbors=chosen)
        write(path.with_suffix('.json'),dict(origin=o,memory_origins=memory_origins(o),records=summaries,
            sample_sha256=sha(path),tail_clipped=True,source_registration_sha256=sha(ROOT/'source_registration.json')))
    return out,base
def design(o,method,control=False):
    g=ev.load(G/f'{o}.npy')
    if control:return g,g[...,None]
    q=ev.load(ROOT/'runs/experts'/method/f'{o}.npy')
    decision=method.rsplit('_',1)[1];b=ev.load(ROOT/'runs/experts'/f'prior_{decision}'/f'{o}.npy')
    d=np.clip(g/(g+1e6)*(q-b),-.5*g,.5*g)
    return g,np.stack([d,g],-1)
