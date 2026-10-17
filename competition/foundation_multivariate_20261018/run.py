"""Pinned TiRex-2 zero-shot forecasts, finite DEV search, frozen historical audit.

This is a pretrained hybrid experiment, not a scratch LSTM.
"""
from pathlib import Path
import os, sys, json, time, argparse, itertools, importlib.metadata as metadata
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'innovation_20261018'))
import common as c
import numpy as np
from scipy.optimize import minimize

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p, x): c.write_json(p, x)

def verify(checkpoint=False):
    p=read(ROOT/'protocol.json');d=c.Data()
    assert p['data']==d.fingerprint
    assert p['source_sha256']==c.sha(__file__)
    assert p['common_sha256']==c.sha(ROOT.parent/'innovation_20261018/common.py')
    assert p['metric_source_sha256']==c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py')
    for o,h in p['baseline_hashes'].items():assert c.sha(c.BASE/f'{o}.npy')==h
    if checkpoint:
        for name,h in read(ROOT/'checkpoint_manifest.json')['files'].items():assert c.sha(ROOT/'checkpoint'/name)==h
    return p

def configs():
    return [dict(name=f'{transform}_{group}_c{context}_clock{int(clock)}',
                 transform=transform, group=group, context=context, clock=clock)
            for transform in ['raw','asinh']
            for group,context,clock in [('uni',288,False), ('uni',576,False),
                ('joint',288,False), ('joint',576,False), ('joint',576,True)]]

def register():
    target=ROOT/'protocol.json'
    if target.exists(): raise RuntimeError('Protocol already frozen; use existing file.')
    d=c.Data()
    write(target, dict(data=d.fingerprint, reference=str(c.BASE.relative_to(ROOT.parent)),
        baseline_hashes={str(o):c.sha(c.BASE/f'{o}.npy') for o in c.ALL+[1728]},
        dev=c.DEV, conf=c.CONF, source_sha256=c.sha(__file__), configs=configs(),
        common_sha256=c.sha(ROOT.parent/'innovation_20261018/common.py'),
        metric_source_sha256=c.sha(ROOT.parent/'lstm_scratch/lstm_lab/core.py'),
        quantiles=[.3,.4,.5], blend_bounds=[0,.6], calibration_bounds=[-.01,.01],
        objectives=['mean','weakest'], frozen_max=2,
        note='All historical intervals previously examined. Reused/overlapping, not blind validation.',
        package='tirex-2==0.3.1', seed=42,
        inference=dict(batch_size=16, use_flex_attention=False, compile=False,
                       tta_sign_flip=False, tta_diff=False, slstm_backend='vanilla')))
    print('PROTOCOL_FROZEN',c.sha(target),flush=True)

def download():
    from huggingface_hub import HfApi, snapshot_download
    manifest=ROOT/'checkpoint_manifest.json'
    revision=read(manifest)['revision'] if manifest.exists() else HfApi(token=False).model_info('NX-AI/TiRex-2').sha
    folder=Path(snapshot_download('NX-AI/TiRex-2',revision=revision,local_dir=str(ROOT/'checkpoint'),
                 allow_patterns=['config.json','model.safetensors'],token=False))
    files={n:c.sha(folder/n) for n in ['config.json','model.safetensors']}
    if manifest.exists(): assert read(manifest)['files']==files
    versions={n:metadata.version(n) for n in ['tirex-2','torch','numpy','flashrnn','mlstm-kernels','huggingface-hub','scipy']}
    write(manifest,dict(repository='NX-AI/TiRex-2',revision=revision,files=files,versions=versions))
    print('CHECKPOINT_READY',revision,versions,flush=True)

def input_arrays(values,clock,origin,cfg):
    # Truncate before computing any normalization/statistic. Future clocks are known.
    history=values[:origin].copy(); start=max(0,origin-cfg['context'])
    scale=np.maximum(history.mean(0),1.)
    x=history[start:]
    if cfg['transform']=='asinh': x=np.arcsinh(x/scale)
    future_clock=clock[start:origin+289].T.copy() if cfg['clock'] else None
    return x.T.astype(np.float32),future_clock,scale

def forecast(model,origin,cfg):
    import torch
    from tirex2 import TimeseriesType
    d=c.Data(); x,clock,scale=input_arrays(d.values,d.clock,origin,cfg)
    # A future-label perturbation must leave every model input and scale unchanged.
    mutated=d.values.copy(); mutated[origin:]=1e13
    check=input_arrays(mutated,d.clock,origin,cfg)
    for a,b in zip((x,clock,scale),check):
        assert a is None and b is None or np.array_equal(a,b)
    cov=None if clock is None else torch.from_numpy(clock)
    groups=[np.arange(217)] if cfg['group']=='joint' else [np.array([j]) for j in range(217)]
    tasks=[TimeseriesType(target=torch.from_numpy(x[g].copy()),past_covariates=None,future_covariates=cov) for g in groups]
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t=time.monotonic()
    with torch.inference_mode():
        result=model.forecast(tasks,prediction_length=289,output_type='numpy',batch_size=16,
                              tta_sign_flip=False,tta_diff=False)
    torch.cuda.synchronize(); elapsed=time.monotonic()-t
    raw=np.concatenate(result,axis=0).astype(np.float64)
    assert raw.shape==(217,9,289) and np.isfinite(raw).all()
    quantiles=[round(float(v),6) for v in model.quantiles]
    assert len(quantiles)==9 and np.all(np.diff(quantiles)>0) and quantiles[0]<=.3 and quantiles[-1]>=.5
    if cfg['transform']=='asinh': raw=np.sinh(np.clip(raw,-30,30))*scale[:,None,None]
    raw=np.maximum(raw,0)
    folder=ROOT/'runs/forecasts'/cfg['name']; folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/f'{origin}.npy',raw)
    write(folder/f'{origin}.json',dict(origin=origin,config=cfg,quantiles=quantiles,
          inference_seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),
          parameters=sum(p.numel() for p in model.model.parameters()),
          prediction_sha256=c.sha(folder/f'{origin}.npy'),prefix_mutation_test=True,
          checkpoint_sha256=c.sha(ROOT/'checkpoint_manifest.json'), protocol_sha256=c.sha(ROOT/'protocol.json')))
    print('FORECAST',cfg['name'],origin,round(elapsed,3),flush=True)

def predictions(cfg,quantile,origins):
    out={}
    for o in origins:
        folder=ROOT/'runs/forecasts'/cfg; m=read(folder/f'{o}.json')
        assert m['protocol_sha256']==c.sha(ROOT/'protocol.json')
        assert m['checkpoint_sha256']==c.sha(ROOT/'checkpoint_manifest.json')
        assert c.sha(folder/f'{o}.npy')==m['prediction_sha256']
        a=np.load(folder/f'{o}.npy',allow_pickle=False); levels=np.array(m['quantiles'])
        hi=int(np.searchsorted(levels,quantile));hi=min(max(1,hi),len(levels)-1);lo=hi-1
        w=(quantile-levels[lo])/(levels[hi]-levels[lo])
        out[o]=((1-w)*a[:,lo,:]+w*a[:,hi,:]).T
    return out

class Score:
    def __init__(self,pred):
        d=c.Data(); self.y=np.stack([d.values[o:o+289].ravel() for o in c.DEV])/1e6
        self.b=np.stack([c.current(o).ravel() for o in c.DEV])/1e6
        p=np.stack([pred[o].ravel() for o in c.DEV])/1e6
        self.d=np.stack([p-self.b,self.b],axis=-1);self.n=self.y.shape[1]
        self.w=np.zeros((3,4,self.n)); self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for i in range(3):
            for j,t in enumerate([.3,1.]):
                mask=self.y[i]>=t;self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.ref=np.array([[c.metrics(d.values[o:o+289],c.current(o))[k] for k in c.METRICS] for o in c.DEV])
        self.ref[:,:2]/=1e6
    def calc(self,x):
        e=self.b+self.d@x-self.y;ae=np.abs(e);se=np.sign(e)
        rmse=np.sqrt((e*e).mean(1));v=np.einsum('fmn,fn->fm',self.w,ae)
        g=np.stack([(self.w[i]*se[i])@self.d[i] for i in range(3)])
        rg=np.stack([e[i]@self.d[i]/self.n/rmse[i] for i in range(3)])
        return np.column_stack([v[:,0],rmse,v[:,1:]])/self.ref, np.concatenate([g[:,:1],rg[:,None],g[:,1:]],1)/self.ref[...,None]

def fit(pred,objective,control=False):
    s=Score(pred); bounds=[(0,0) if control else (0,.6),(-.01,.01)]
    if objective=='mean':
        fun=lambda x:s.calc(x)[0].mean();jac=lambda x:s.calc(x)[1].mean((0,1))
        cons=[dict(type='ineq',fun=lambda x:1.02-s.calc(x)[0].ravel(),jac=lambda x:-s.calc(x)[1].reshape(-1,2)),
              dict(type='ineq',fun=lambda x:1.-s.calc(x)[0].mean(0),jac=lambda x:-s.calc(x)[1].mean(0))]
        result=minimize(fun,[0,0],jac=jac,bounds=bounds,constraints=cons,method='SLSQP',options=dict(maxiter=150,ftol=1e-10))
        x=result.x
    else:
        cons=[dict(type='ineq',fun=lambda z:1.02-s.calc(z[:2])[0].ravel(),jac=lambda z:np.column_stack([-s.calc(z[:2])[1].reshape(-1,2),np.zeros(15)])),
              dict(type='ineq',fun=lambda z:z[2]-s.calc(z[:2])[0].mean(0),jac=lambda z:np.column_stack([-s.calc(z[:2])[1].mean(0),np.ones(5)]))]
        result=minimize(lambda z:z[2], [0,0,1],jac=lambda z:np.array([0.,0.,1.]),bounds=bounds+[(0,1.02)],
                        constraints=cons,method='SLSQP',options=dict(maxiter=150,ftol=1e-10)); x=result.x[:2]
    merged={o:c.current(o)+x[0]*(pred[o]-c.current(o))+x[1]*c.current(o) for o in c.DEV}
    r=c.report(merged,c.DEV)
    # Match analytical score to canonical scorer, and reject material constraint violation.
    assert np.allclose(s.calc(x)[0],[row['ratios'] for row in r['folds']],rtol=1e-10,atol=1e-10)
    residuals=np.concatenate([np.asarray(con['fun'](result.x)).ravel() for con in cons])
    valid=bool(result.success and residuals.min()>=-1e-7)
    return dict(alpha=float(x[0]),calibration=float(x[1]),objective=objective,valid_fit=valid,
                minimum_constraint_slack=float(residuals.min()),
                optimizer_success=bool(result.success),optimizer_message=str(result.message),report=r)

def select():
    p=verify(); rows=[]
    for obj in p['objectives']:
        rows.append(dict(name='calibration_'+obj,config=None,quantile=None,**fit({o:c.current(o) for o in c.DEV},obj,True)))
    for cfg in p['configs']:
        for q in p['quantiles']:
            pred=predictions(cfg['name'],q,c.DEV)
            for obj in p['objectives']:
                rows.append(dict(name=f'{cfg["name"]}_q{q}_{obj}',config=cfg['name'],quantile=q,**fit(pred,obj)))
    # Select once using only DEV, prefer five metrics and meaningful actual model contribution.
    ranked=sorted([r for r in rows if r['config'] is not None and r['valid_fit'] and r['report']['eligible'] and r['alpha']>1e-5],
                  key=lambda r:(not r['report']['preferred'],-r['report']['mean_gain_percent']))
    chosen=[]
    for r in ranked:
        if (r['config'],r['quantile']) not in [(v['config'],v['quantile']) for v in chosen]: chosen.append(r)
        if len(chosen)==2:break
    write(ROOT/'runs/development.json',rows)
    frozen=ROOT/'runs/frozen.json'
    if frozen.exists(): raise RuntimeError('Already frozen; do not overwrite selection.')
    write(frozen,dict(selected=chosen,protocol_sha256=c.sha(ROOT/'protocol.json'),development_sha256=c.sha(ROOT/'runs/development.json')))
    print('FROZEN',[(r['name'],r['report']['mean_gain_percent']) for r in chosen],flush=True)

def evaluate():
    verify()
    f=read(ROOT/'runs/frozen.json');out=[]
    assert f['protocol_sha256']==c.sha(ROOT/'protocol.json')
    assert f['development_sha256']==c.sha(ROOT/'runs/development.json')
    for r in f['selected']:
        pred=predictions(r['config'],r['quantile'],c.ALL+[1728]);merged={}
        folder=ROOT/'runs/candidates'/r['name'];folder.mkdir(parents=True,exist_ok=True)
        for o in c.ALL+[1728]:
            b=c.current(o);merged[o]=b+r['alpha']*(pred[o]-b)+r['calibration']*b
            assert np.isfinite(merged[o]).all() and (merged[o]>=0).all()
            np.save(folder/f'{o}.npy',merged[o])
        out.append(dict(name=r['name'],recipe=r,all=c.report(merged,c.ALL),confirmation=c.report(merged,c.CONF),
                        predictions={str(o):c.sha(folder/f'{o}.npy') for o in c.ALL+[1728]}))
    write(ROOT/'runs/audit.json',out)
    print('AUDIT',[(r['name'],r['all']['mean_gain_percent'],r['all']['metric_wins']) for r in out],flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['register','download','dev','select','confirm','evaluate','smoke'])
    a=parser.parse_args()
    if a.mode=='register':return register()
    if a.mode=='download':return download()
    if a.mode=='select':return select()
    if a.mode=='evaluate':return evaluate()
    p=verify(checkpoint=True)
    import torch
    from tirex2 import load_model
    torch.manual_seed(42);torch.set_num_threads(4)
    model=load_model(ROOT/'checkpoint',device='cuda',use_flex_attention=False,compile=False)
    # Official FlashRNN PyTorch implementation on CUDA avoids unavailable host C++20 toolchain.
    # Weights and all forecast/search settings are unchanged; backend is recorded before scoring.
    if p['inference'].get('slstm_backend')=='vanilla':
        from tirex2.model.component.flashrnn_slstm import _FlashRNNLayer
        for module in model.model.modules():
            if isinstance(module,_FlashRNNLayer):
                module.config.backend='vanilla'
                module.config._flashrnn_config=None
    todo=p['configs']
    origins=c.DEV
    if a.mode=='smoke':todo=todo[:1];origins=[720]
    if a.mode=='confirm':
        names={r['config'] for r in read(ROOT/'runs/frozen.json')['selected']}
        todo=[r for r in todo if r['name'] in names];origins=c.CONF+[1728]
    for cfg in todo:
        for o in origins:
            target=ROOT/'runs/forecasts'/cfg['name']/f'{o}.json'
            if target.exists():
                info=read(target)
                assert info['protocol_sha256']==c.sha(ROOT/'protocol.json')
                assert info['checkpoint_sha256']==c.sha(ROOT/'checkpoint_manifest.json')
                assert info['prediction_sha256']==c.sha(target.with_suffix('.npy')); continue
            forecast(model,o,cfg)
    print('DONE',a.mode,flush=True)

if __name__=='__main__': main()
