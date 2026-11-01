"""Re-run archived context/scale/coordinate/grouping routes with the two baseline FMs.

Coordinate and total/share inverse-quantile outputs are heuristics, not calibrated
joint distributions. Orthogonal reconstruction is restricted to median decisions.
"""
from pathlib import Path
import sys,os,argparse,time,traceback,gc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from common import *
MODELROOT=Path('/root/aie1903_cell30_20261031/models')

def recipes():
    out=[]
    for transform in ['raw','asinh','log1p']:
        for context in [288,576,1152]:
            out.append(dict(name=f'{transform}_c{context}',transform=transform,context=context))
    out += [dict(name=f'raw_downsample{k}',transform='raw',context=1152,downsample=k) for k in [3,6]]
    out += [dict(name=f'raw_{g}',transform='raw',context=576,group=g) for g in ['uni','ward','random','totalshare','orthogonal','seasonaldiff']]
    out += [dict(name='raw_noclock',transform='raw',context=576,clock=False)]
    return out

def transform_inputs(values,origin,cfg):
    prefix=np.array(values[:origin],dtype=np.float64,copy=True);scale=np.maximum(prefix.mean(0),1.)
    raw=prefix[-cfg['context']:];meta={'scale':scale};group=cfg.get('group','joint')
    if group=='seasonaldiff':
        available=min(cfg['context'],origin-288);raw=prefix[-available:]-prefix[-available-288:-288]
        # Each future horizon uses a visible seasonal mean; h289 never accesses future.
        meta['anchor']=seasonal(prefix,origin)
    elif group=='orthogonal':
        z=(prefix-scale)/np.maximum(prefix.std(0),1.);u,s,v=np.linalg.svd(z,full_matrices=False)
        meta.update(mean=scale,std=np.maximum(prefix.std(0),1.),basis=v)
        raw=((raw-scale)/meta['std'])@v.T
    elif group=='totalshare':
        total=raw.sum(1,keepdims=True);raw=np.concatenate([total,raw/np.maximum(total,1.)],axis=1)
        scale=np.maximum(np.mean(raw,axis=0),1e-6);meta['scale']=scale
    if cfg['transform']=='asinh':raw=np.arcsinh(raw/scale)
    elif cfg['transform']=='log1p':raw=np.log1p(raw)
    factor=cfg.get('downsample',1)
    if factor>1:raw=raw[-(len(raw)//factor)*factor:].reshape(-1,factor,raw.shape[1]).mean(1)
    return raw,meta

def groups_for(x,cfg):
    n=x.shape[1];group=cfg.get('group','joint')
    if group=='uni':return [np.array([j]) for j in range(n)]
    if group in ['ward','random']:
        if group=='random':labels=np.random.default_rng(42).permutation(n)%max(1,n//16)
        else:
            from sklearn.cluster import AgglomerativeClustering
            z=(x-x.mean(0))/np.maximum(x.std(0),1e-8)
            labels=AgglomerativeClustering(n_clusters=max(1,n//16),linkage='ward').fit_predict(z.T)
        return [np.where(labels==k)[0] for k in np.unique(labels)]
    return [np.arange(n)]

def model_load(family):
    if family=='chronos':
        from chronos import Chronos2Pipeline
        return Chronos2Pipeline.from_pretrained(MODELROOT/'chronos-2',local_files_only=True,device_map='cuda')
    from timesfm3 import ModelConfig,TimesFM3Evaluator
    return TimesFM3Evaluator(ModelConfig(checkpoint_path=str(MODELROOT/'timesfm-3'),per_core_batch_size=4,device='cuda'))

def predict(model,family,data,origin,cfg):
    x,meta=transform_inputs(data.values,origin,cfg);changed=data.values.copy();changed[origin:]=1e12
    xx,mm=transform_inputs(changed,origin,cfg);assert np.allclose(x,xx,rtol=1e-12,atol=1e-12)
    k=cfg.get('downsample',1);h=int(np.ceil(289/k));n=x.shape[1];qlevels=[.1,.2,.3,.4,.5,.6,.7,.8,.9]
    step=pd.Timedelta(minutes=5*k);start=data.timestamps[origin]-step*len(x)
    stamps=pd.date_range(start,periods=len(x)+h,freq=step)
    minutes=stamps.hour*60+stamps.minute;clock=np.stack([np.sin(2*np.pi*minutes/1440),np.cos(2*np.pi*minutes/1440)]).astype(np.float32)
    raw=np.empty((9,h,n),dtype=np.float64)
    for group in groups_for(x,cfg):
        context=x[:,group].T.astype(np.float32)
        if family=='timesfm':
            kwargs=dict(contexts=[context],horizon=h,return_quantiles=True,use_symmetric_averaging=False,make_positive=cfg.get('group') not in ['orthogonal','seasonaldiff'],sort_quantiles=True,use_znorm=False,padding_mode='none')
            if cfg.get('clock',True):kwargs['past_future_covariates']=[clock.copy()]
            pred=list(model.predict_batch(**kwargs))[0]
            raw[:,:,group]=np.asarray(pred.quantiles).transpose(2,1,0)
        else:
            frames=[];future=[]
            for index,series in zip(group,context):
                row=dict(id=str(index),timestamp=stamps[:len(x)],target=series);fr=dict(id=str(index),timestamp=stamps[len(x):])
                if cfg.get('clock',True):
                    row.update(sin_tod=clock[0,:len(x)],cos_tod=clock[1,:len(x)]);fr.update(sin_tod=clock[0,len(x):],cos_tod=clock[1,len(x):])
                frames.append(pd.DataFrame(row));future.append(pd.DataFrame(fr))
            kwargs=dict(prediction_length=h,quantile_levels=qlevels,id_column='id',timestamp_column='timestamp',target='target',context_length=2048,batch_size=96,cross_learning=cfg.get('group') in ['joint','ward','random','totalshare','orthogonal'])
            if cfg.get('clock',True):kwargs['future_df']=pd.concat(future)
            p=model.predict_df(pd.concat(frames),**kwargs)
            for qi,level in enumerate(qlevels):
                col=str(level) if str(level) in p else level
                raw[qi,:,group]=p.pivot(index='timestamp',columns='id',values=col).reindex(index=stamps[len(x):],columns=[str(v) for v in group]).to_numpy().T
    if k>1:
        xp=np.arange(h)*k+(k-1)/2;expanded=np.empty((9,289,n))
        for qi in range(9):
            for j in range(n):expanded[qi,:,j]=np.interp(np.arange(289),xp,raw[qi,:,j])
        raw=expanded
    if cfg['transform']=='asinh':raw=np.sinh(raw)*meta['scale'][None,None,:]
    elif cfg['transform']=='log1p':raw=np.expm1(raw)
    group=cfg.get('group')
    if group=='seasonaldiff':raw+=meta['anchor'][None]
    elif group=='orthogonal':
        raw=(raw[4:5]@meta['basis'])*meta['std'][None,None,:]+meta['mean'][None,None,:];qlevels=[.5]
    elif group=='totalshare':
        shares=np.maximum(raw[:,:,1:],0);shares/=np.maximum(shares.sum(-1,keepdims=True),1e-12)
        raw=np.maximum(raw[:,:,:1],0)*shares
    assert raw.shape==(len(qlevels),289,CELLS) and np.isfinite(raw).all(),raw.shape
    return np.maximum(raw,0),qlevels

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('family',choices=['chronos','timesfm']);p.add_argument('--origins',type=int,nargs='+',default=DEV);p.add_argument('--config',nargs='+');a=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(42);d=Data();model=model_load(a.family)
    for cfg in recipes():
        if a.config and cfg['name'] not in a.config:continue
        for o in a.origins:
            path=RUN/'experts'/f'{a.family}_variants'/cfg['name']/str(o);path.mkdir(parents=True,exist_ok=True)
            if (path/'complete.json').exists():continue
            try:
                tick=time.perf_counter();q,levels=predict(model,a.family,d,o,cfg);np.save(path/'quantiles.npy',q)
                meta=dict(config=cfg,origin=o,quantiles=levels,shape=list(q.shape),seconds=time.perf_counter()-tick,data=d.fingerprint,source_sha=sha(__file__))
                if o in DEV:meta['dev_scores']={str(v):evaluate(d,o,q[i]) for i,v in enumerate(levels)}
                write(path/'complete.json',meta);print('BASE_VARIANT_OK',TRACK,a.family,cfg['name'],o,meta['seconds'],flush=True)
            except Exception:write(path/'failure.json',dict(error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
