"""Contest-history-only closed-form ridge and deterministic analog forecasting."""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'lstm_scratch'))
from lstm_lab.core import Data, metrics, METRICS, sha, read_json, write_json
H, P = 289, 288
DEV, CONF, ALL = [720, 864, 1008], [576, 1152, 1439], [576,720,864,1008,1152,1439,1728]

def configs():
    ridge = [dict(id=f'ridge_t{tail}_a{alpha:g}', kind='ridge', tail=tail, alpha=alpha,
                  context=288, horizon_knots=13, stride=6)
             for tail in (24,72,288) for alpha in (.0001,.001,.01,.1)]
    analog = [dict(id=f'analog_c{context}_k{k}_clock{gate}', kind='analog', context=context,
                   k=k, clock_gate=gate, stride=6, exclusion_radius=12)
              for context in (48,96) for k in (8,32) for gate in (0,12)]
    return ridge + analog

def source_hash():
    files = [ROOT/'innovation.py', ROOT/'protocol.json', ROOT.parent/'lstm_scratch/lstm_lab/core.py']
    return hashlib.sha256(''.join(p.name+sha(p) for p in files).encode()).hexdigest()

def horizon_basis():
    knots=np.linspace(0,H-1,13)
    return np.maximum(1-np.abs(np.arange(H)[:,None]-knots[None,:])/(knots[1]-knots[0]),0)

def seasonal_log(history, origin):
    """At h=288, origin itself is unavailable and explicitly excluded."""
    log=np.log1p(np.asarray(history[:origin],dtype=np.float64))
    out=np.empty((H,log.shape[1]))
    for h in range(H):
        ix=np.arange(origin+h-P,-1,-P); ix=ix[ix<origin]
        assert len(ix) and ix.max()<origin
        out[h]=log[ix].mean(0)
    return out

def features(history, origin, tail):
    x=np.log1p(np.asarray(history[origin-288:origin],dtype=np.float64))
    assert x.shape[0]==288
    mu=x[-tail:].mean(0); scale=np.maximum(x[-tail:].std(0),.1)
    z=(x-mu)/scale
    pooled=z.reshape(24,12,-1).mean(1).T
    recent=z[-24:].reshape(6,4,-1).mean(1).T
    phase=2*np.pi*(origin%288)/288
    clock=np.broadcast_to([np.sin(phase),np.cos(phase)],(x.shape[1],2))
    phi=np.column_stack([pooled,recent,mu,np.log(scale),clock])
    return phi,scale

def ridge_system(history, cfg):
    """Partial visible targets only, equal total weight for each forecast step.

    Model residual(t,h)=phi(t)' W B(h). Normal equations use Kronecker
    accumulation by query origin; no padded unknown target enters arithmetic.
    """
    cutoff=len(history); ts=list(range(288,cutoff,6)); B=horizon_basis()
    items=[features(history,t,cfg['tail']) for t in ts]
    allphi=np.concatenate([item[0] for item in items])
    center=allphi.mean(0); spread=np.maximum(allphi.std(0),.05)
    dim=allphi.shape[1]+1; dh=B.shape[1]
    count=np.array([sum(t+h<cutoff for t in ts) for h in range(H)],dtype=float)
    weights=np.divide(1,count,out=np.zeros_like(count),where=count>0)
    G=np.zeros((dim*dh,dim*dh)); rhs=np.zeros((dim,dh)); n=0.
    max_read=-1
    for t,(phi,scale) in zip(ts,items):
        X=np.column_stack([np.ones(phi.shape[0]),(phi-center)/spread])
        m=min(H,cutoff-t); visible=np.log1p(history[t:t+m])
        assert len(visible)==m and t+m<=cutoff
        Y=((visible-seasonal_log(history,t)[:m])/scale).T
        b=B[:m]; w=weights[:m]
        G+=np.kron(b.T@(w[:,None]*b), X.T@X)
        rhs+=X.T@(Y*w)@b
        n+=X.shape[0]*w.sum(); max_read=max(max_read,t+m-1)
    return dict(G=G/n,rhs=rhs.reshape(-1,order='F')/n,center=center,spread=spread,
                dim=dim,dh=dh,origin=cutoff,visible_horizon_counts=count,max_training_index=max_read)

def fit_ridge(history,cfg,system=None):
    system=ridge_system(history,cfg) if system is None else system
    G=system['G']; penalty=np.eye(len(G))*cfg['alpha']
    # Penalize intercept at 1% strength; smooth horizon basis remains shared.
    penalty[np.arange(system['dh'])*system['dim'],np.arange(system['dh'])*system['dim']]*=.01
    W=np.linalg.solve(G+penalty,system['rhs']).reshape(system['dim'],system['dh'],order='F')
    return dict(kind=np.array('ridge'),cfg=np.array(json.dumps(cfg)),origin=np.array(len(history)),
                W=W,center=system['center'],spread=system['spread'],history=np.asarray(history).copy(),
                visible_horizon_counts=system['visible_horizon_counts'],max_training_index=np.array(system['max_training_index']))

def analog_index(history,cfg):
    cutoff=len(history); length=cfg['context']; ts=np.arange(length,cutoff-H+1,cfg['stride'])
    assert len(ts)>0 and int(ts.max())+H<=cutoff
    log=np.log1p(history); fs=[]; mus=[]; scales=[]
    for t in ts:
        x=log[t-length:t]; mu=x.mean(0); scale=np.maximum(x.std(0),.1)
        z=(x-mu)/scale
        fs.append(z.reshape(24,length//24,-1).mean(1).T)
        mus.append(mu);scales.append(scale)
    return dict(features=np.concatenate(fs),mu=np.concatenate(mus),scale=np.concatenate(scales),
                starts=np.repeat(ts,history.shape[1]),cells=np.tile(np.arange(history.shape[1]),len(ts)))

def predict_analog(history,cfg,return_audit=False):
    cutoff=len(history); length=cfg['context']; bank=analog_index(history,cfg)
    x=np.log1p(history[-length:]); mu=x.mean(0); scale=np.maximum(x.std(0),.1)
    query=((x-mu)/scale).reshape(24,length//24,-1).mean(1).T
    feat=bank['features']; dist=(query**2).sum(1)[:,None]+(feat**2).sum(1)[None,:]-2*query@feat.T
    dist=np.maximum(dist,0)/24
    if cfg['clock_gate']:
        delta=np.abs((bank['starts']-cutoff+144)%288-144)
        dist[:,delta>cfg['clock_gate']]=np.inf
    out=np.empty((H,history.shape[1])); selected=[]; allweights=[]
    log=np.log1p(history)
    for c in range(history.shape[1]):
        chosen=[]
        for idx in np.argsort(dist[c],kind='stable'):
            if not np.isfinite(dist[c,idx]):break
            if any(bank['cells'][idx]==bank['cells'][j] and abs(bank['starts'][idx]-bank['starts'][j])<=cfg['exclusion_radius'] for j in chosen):continue
            chosen.append(int(idx))
            if len(chosen)==cfg['k']:break
        if not chosen:raise ValueError('No causally eligible analog; no fallback silently fitted')
        ids=np.asarray(chosen); d=dist[c,ids]; temperature=max(float(np.median(d)),1e-3)
        weights=np.exp(-(d-d.min())/temperature);weights/=weights.sum()
        trajectories=np.array([(log[t:t+H,cell]-bank['mu'][idx])/bank['scale'][idx]
                               for idx,t,cell in zip(ids,bank['starts'][ids],bank['cells'][ids])])
        out[:,c]=mu[c]+scale[c]*(weights@trajectories)
        selected.append([[int(bank['starts'][i]),int(bank['cells'][i])] for i in ids]);allweights.append(weights.tolist())
    prediction=np.maximum(np.expm1(np.clip(out,0,25)),0)
    audit=dict(query_origin=cutoff,max_successor_index=int(bank['starts'].max()+H-1),
               eligible_candidates=len(bank['starts']),selected=selected,weights=allweights)
    return (prediction,audit) if return_audit else prediction

def predict_model(model):
    cfg=json.loads(str(model['cfg'])); history=model['history']; origin=int(model['origin'])
    assert len(history)==origin and np.isfinite(history).all()
    if cfg['kind']=='analog':return predict_analog(history,cfg)
    phi,scale=features(history,origin,cfg['tail'])
    X=np.column_stack([np.ones(phi.shape[0]),(phi-model['center'])/model['spread']])
    resid=(X@model['W']@horizon_basis().T).T*scale
    result=np.expm1(np.clip(seasonal_log(history,origin)+resid,0,25))
    assert result.shape==(289,history.shape[1]) and np.isfinite(result).all()
    return result

def fit(history,cfg,system=None):
    history=np.asarray(history,dtype=np.float64)
    if cfg['kind']=='ridge':return fit_ridge(history,cfg,system)
    return dict(kind=np.array('analog'),cfg=np.array(json.dumps(cfg)),origin=np.array(len(history)),history=history.copy())

def run_one(data,cfg,origin,directory,system=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():
        saved=read_json(directory/'complete.json')
        assert saved['source_hash']==source_hash() and saved['config']==cfg
        assert saved['prediction_sha256']==sha(directory/'prediction.npy')
        return saved
    start=time.perf_counter();model=fit(data.values[:origin],cfg,system)
    pred=predict_model(model);np.savez_compressed(directory/'model.npz',**model)
    with np.load(directory/'model.npz',allow_pickle=False) as bundle: loaded={k:bundle[k] for k in bundle.files}
    reload_pred=predict_model(loaded)
    assert np.array_equal(pred,reload_pred), 'Fixed-model reload must be bitwise equal in this process'
    np.save(directory/'prediction.npy',pred)
    score=metrics(data.values[origin:origin+H],pred) if origin+H<=len(data.values) else None
    record=dict(config=cfg,origin=origin,seconds=time.perf_counter()-start,metrics=score,source_hash=source_hash(),
                prediction_sha256=sha(directory/'prediction.npy'),model_sha256=sha(directory/'model.npz'),
                history_sha256=hashlib.sha256(model['history'].tobytes()).hexdigest(),reload_equal=True)
    write_json(directory/'complete.json',record);return record

def register():
    import platform, pandas as pd
    data=Data();path=ROOT/'runs/registration.json'
    if path.exists():assert read_json(path)['source_hash']==source_hash();return
    write_json(path,dict(created_epoch=time.time(),source_hash=source_hash(),data=data.fingerprint,configs=configs(),
                         python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),
                         gpu_used=False,random_seed='Not applicable: deterministic exact solve and raw-distance retrieval'))

def check_registration():
    frozen=read_json(ROOT/'runs/registration.json'); assert frozen['source_hash']==source_hash(),'Frozen source changed'
    assert frozen['data']==Data().fingerprint

def search():
    check_registration();data=Data(); start=time.perf_counter()
    for origin in DEV:
        systems={}
        for cfg in configs():
            path=ROOT/'runs/dev'/cfg['id']/str(origin)
            if cfg['kind']=='ridge' and not (path/'complete.json').exists() and cfg['tail'] not in systems:
                systems[cfg['tail']]=ridge_system(data.values[:origin],cfg)
            row=run_one(data,cfg,origin,path,systems.get(cfg.get('tail')))
            print(json.dumps(dict(config=cfg['id'],origin=origin,seconds=row['seconds'],metrics=row['metrics'])),flush=True)
    write_json(ROOT/'runs/search_time.json',dict(cpu_wall_seconds=time.perf_counter()-start,gpu_seconds=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['register','search']);args=p.parse_args()
    globals()[args.command]()
