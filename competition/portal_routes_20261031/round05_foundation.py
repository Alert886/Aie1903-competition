"""Independent foundation distribution research; pure training never imports it."""
import gc,time,os
import torch
from round05_protocol import *
from experts import base_variants as variants
from distribution_decision_round import prefix_scales,decision

DIRECTORY=OUT/'hybrid'
RECIPES=[(family,transform) for family in ['chronos','timesfm'] for transform in ['raw','log1p']]

def main():
    register();DIRECTORY.mkdir(parents=True,exist_ok=True)
    reg=dict(source=sha(__file__),adapter_source=sha(ROOT/'experts/base_variants.py'),
        recipes=RECIPES,context=1152,group='joint',clock=True,expert_weight=.2,
        transform_inversion='each quantile before any decision',exposed_history=True,
        inference_times_are_benchmarks=False,
        protocol=sha(OUT/'protocol.json'))
    reg['recipes']=[list(x) for x in RECIPES]
    path=DIRECTORY/'registration.json'
    if path.exists():assert read(path)==reg
    else:write(path,reg)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    variants.MODELROOT=Path(os.environ.get('AIE_MODELS','/root/aie1903/models'))
    d=Data();rows=[];quantiles={}
    for family in ['chronos','timesfm']:
        model=variants.model_load(family)
        for transform in ['raw','log1p']:
            name=f'{family}_{transform}';folder=DIRECTORY/name;folder.mkdir(exist_ok=True)
            predictions={};native_predictions={};times=[]
            for o in ORIGINS:
                path=folder/f'quantiles_{o}.npy'
                if path.exists():q=np.load(path)
                else:
                    tick=time.perf_counter()
                    q,levels=variants.predict(model,family,d,o,dict(name=name,transform=transform,context=1152,group='joint',clock=True))
                    np.testing.assert_allclose(levels,np.arange(1,10)/10)
                    # Sorting restores order if numerical or model-level crossings occur.
                    crossing=int((np.diff(q,axis=0)<-1e-6).sum());q=np.sort(q,axis=0)
                    np.save(path,q);times.append(dict(origin=o,seconds=time.perf_counter()-tick,crossings_before_rearrangement=crossing))
                    print('FOUNDATION05',TRACK,name,o,times[-1],flush=True)
                quantiles[name,o]=q
                scale,freq=prefix_scales(d.values[:o]);p=decision(q,scale,freq)
                b=baseline(o);confidence=1/(1+np.maximum(q[6]-q[2],0)/np.maximum(b,THRESHOLDS[0]))
                delta=confidence*np.clip(p-b,-.25*b,.25*b)
                np.save(folder/f'point_{o}.npy',p);np.save(folder/f'direction_{o}.npy',delta)
                predictions[o]=b+.2*delta;np.save(folder/f'prediction_{o}.npy',predictions[o])
                native_predictions[o]=b+.2*np.clip(.5*(q[3]+q[4])-b,-.25*b,.25*b)
            rows.append(dict(name=name,risk=result(predictions),native=result(native_predictions),timing=times))
        del model;gc.collect();torch.cuda.empty_cache()
    # Equal linear mixture of predictive distributions, not averaging their quantiles.
    predictions={};folder=DIRECTORY/'equal_distribution_pool';folder.mkdir(exist_ok=True)
    for o in ORIGINS:
        sample=np.concatenate([quantiles[f'{f}_{t}',o] for f,t in RECIPES]+[np.load(RUN/'toto25b_fixed_20261101'/f'quantiles_{o}.npy')])
        scale,freq=prefix_scales(d.values[:o]);p=decision(sample,scale,freq);b=baseline(o)
        low,high=np.quantile(sample,[.3,.7],axis=0)
        confidence=1/(1+(high-low)/np.maximum(b,THRESHOLDS[0]))
        delta=confidence*np.clip(p-b,-.25*b,.25*b)
        np.save(folder/f'point_{o}.npy',p);np.save(folder/f'direction_{o}.npy',delta)
        predictions[o]=b+.2*delta;np.save(folder/f'prediction_{o}.npy',predictions[o])
    rows.append(dict(name='equal_distribution_pool',risk=result(predictions)))
    write(DIRECTORY/'result.json',dict(rows=rows,exposed_history=True))
    for row in rows:print('HYBRID05_RESULT',TRACK,row['name'],row['risk'],flush=True)

if __name__=='__main__':main()
