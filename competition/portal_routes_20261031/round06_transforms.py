"""Matched native experts on stabilized levels and seasonal log increments."""
import os,gc,time
import torch
from experts import base_variants as variants
from distribution_decision_round import prefix_scales,decision
from round06_protocol import *

ARMS=['asinh','sqrt','logdiff']

def diff_quantiles(model,family,d,o):
    z=np.log1p(d.values[:o]);length=min(1152,o-288)
    x=(z[288:]-z[:-288])[-length:];clock=d.clock[o-length:o+289].T.copy()
    if family=='timesfm':
        item=list(model.predict_batch(contexts=[x.T.astype(np.float32)],horizon=289,return_quantiles=True,
            use_symmetric_averaging=False,make_positive=False,sort_quantiles=True,use_znorm=False,padding_mode='none',past_future_covariates=[clock]))[0]
        delta=np.asarray(item.quantiles).transpose(2,1,0).astype(float)
    else:
        history=[];future=[]
        for c in range(CELLS):
            history.append(pd.DataFrame(dict(id=str(c),timestamp=d.timestamps[o-length:o],target=x[:,c],sin_tod=clock[0,:length],cos_tod=clock[1,:length])))
            future.append(pd.DataFrame(dict(id=str(c),timestamp=d.timestamps[o:o+289],sin_tod=clock[0,length:],cos_tod=clock[1,length:])))
        pred=model.predict_df(pd.concat(history),future_df=pd.concat(future),prediction_length=289,
            quantile_levels=np.arange(1,10)/10,id_column='id',timestamp_column='timestamp',target='target',context_length=2048,batch_size=96,cross_learning=True)
        delta=np.stack([pred.pivot(index='timestamp',columns='id',values=str(float(q))).reindex(index=d.timestamps[o:o+289],columns=[str(c) for c in range(CELLS)]).to_numpy() for q in np.arange(1,10)/10])
    assert delta.shape==(9,289,CELLS)
    delta=np.sort(delta,axis=0);encoded=delta.copy();encoded[:,:288]+=z[-288:][None]
    encoded[:,288]+=encoded[:,0] # predicted h=0, never unseen true value at o.
    return np.expm1(np.clip(encoded,0,23))

def forecast(model,family,d,o,arm):
    if arm=='logdiff':return diff_quantiles(model,family,d,o)
    if arm=='asinh':return variants.predict(model,family,d,o,dict(transform='asinh',context=1152,group='joint',clock=True))[0]
    wrapped=Data();wrapped.values=np.sqrt(d.values)
    q,_=variants.predict(model,family,wrapped,o,dict(transform='raw',context=1152,group='joint',clock=True))
    return q.square() if hasattr(q,'square') else q**2

def main():
    register();out=OUT/'transforms';out.mkdir(exist_ok=True)
    reg=dict(source=sha(__file__),adapter_source=sha(ROOT/'experts/base_variants.py'),arms=ARMS,families=['timesfm','chronos'],
        context=1152,clock=True,weight=.25,clip=.5,confidence=[False,True],
        logdiff_h289='recursive previous prediction; comonotone quantile addition is a heuristic, not a calibrated joint law',exposed_history=True)
    path=out/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    d=Data();torch.set_num_threads(4);torch.manual_seed(42);variants.MODELROOT=Path(os.environ.get('AIE_MODELS','/root/aie1903/models'));rows=[]
    for family in reg['families']:
        model=variants.model_load(family)
        for arm in ARMS:
            name=f'{family}_{arm}';folder=out/'native'/name;folder.mkdir(parents=True,exist_ok=True);ps={False:{},True:{}};records=[]
            for o in ORIGINS:
                file=folder/f'quantiles_{o}.npy';tick=time.perf_counter()
                if file.exists():q=np.load(file)
                else:
                    q=np.sort(forecast(model,family,d,o,arm),axis=0);np.save(file,q)
                assert q.shape==(9,289,CELLS) and np.isfinite(q).all() and (q>=0).all()
                if o==720:
                    changed=Data();changed.values[o:]=1e12;again=forecast(model,family,changed,o,arm)
                    np.testing.assert_allclose(q,np.sort(again,axis=0),rtol=2e-5,atol=.05)
                scale,freq=prefix_scales(d.values[:o]);point=decision(q,scale,freq);np.save(folder/f'point_{o}.npy',point)
                b=baseline(o);confidence=1/(1+(q[6]-q[2])/np.maximum(b,THRESHOLDS[0]))
                for shrink in [False,True]:ps[shrink][o]=b+.25*(confidence if shrink else 1)*np.clip(point-b,-.5*b,.5*b)
                records.append(dict(origin=o,seconds=time.perf_counter()-tick,last_context=o-1))
                print('TRANSFORM06',TRACK,name,o,flush=True)
            write(folder/'records.json',dict(records=records,prefix_prediction_invariance=True))
            for shrink in ps:rows.append(save(f'transforms/{name}_confidence{shrink}',ps[shrink]))
        del model;gc.collect();torch.cuda.empty_cache()
    write(out/'result.json',dict(rows=rows))

if __name__=='__main__':main()
