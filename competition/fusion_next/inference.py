"""Recommended prediction entry point: accelerate the unchanged previous best.

Precomputed, hash-checked foundation forecasts are required. Their model inference
is outside the reported timing; feature construction and the entire fusion are in it.
"""
import argparse,importlib.util,time
import torch
import lightgbm as lgb
from support import *
from common import cache
from fast_pipeline import base_features,recurrent_batch
from gpu_tree import GPUForest
from finish import apply
from speed import measure


def load(origin=1728,device='cuda'):
    if device=='cpu':
        from speed import load as shared
        old,run=shared(origin,device)
        return run,old
    spec=importlib.util.spec_from_file_location('unchanged_prior',PARENT/'predict_candidate.py')
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    old,entries=previous.load(origin,device)
    from research.model import decode
    data=Data();history=data.values[:origin].copy()
    c,t=cache('chronos',origin),cache('timesfm',origin);rawp=.5*(c+t)
    tree=lgb.Booster(model_str=(PARENT/f'runs/final_models/{origin}/tree.txt').read_text(encoding='utf-8'))
    forest=GPUForest(tree);first,saved,_=entries[0]
    for _,s,_ in entries:assert s['scaler']==saved['scaler']
    reference=enhanced(origin);coeff=read_json(PARENT/'runs/frozen.json')['selection']['coefficients']
    def run():
        batch=recurrent_batch(data,origin,first.cfg,saved['scaler'],device)
        with torch.inference_mode():
            preds=[decode(model(batch).float(),batch,model.cfg).cpu().numpy().T.astype('float64') for model,_,_ in entries]
        fx=base_features(history,origin,c,t)
        delta=forest.predict(fx.reshape(-1,fx.shape[-1])).reshape(289,217)
        p=np.maximum(np.expm1(np.log1p(rawp)+np.clip(delta,-1,1)),0)
        return apply(reference,p,np.mean(preds,axis=0),coeff)
    return run,old


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['predict','verify','benchmark'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--origins',type=int,nargs='+',default=[1728])
    parser.add_argument('--out',type=Path);a=parser.parse_args();torch.set_num_threads(4)
    assert not a.out or (a.mode=='predict' and a.origins==[1728])
    records=[]
    for origin in a.origins:
        begin=time.perf_counter();run,old=load(origin,a.device);pred=run()
        if a.device=='cuda':torch.cuda.synchronize()
        cold=time.perf_counter()-begin
        expected=current(origin)
        np.testing.assert_allclose(pred,expected,rtol=2e-4 if a.device=='cpu' else 2e-6,atol=1 if a.device=='cpu' else .05)
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        row={'origin':origin,'maximum_absolute_difference':float(np.abs(pred-expected).max()),
             'cold_load_and_first_prediction_seconds':cold}
        if origin!=1728:
            y=Data().values[origin:origin+289]
            row['metric_max_relative_difference']=max(abs(metrics(y,pred)[k]/metrics(y,expected)[k]-1) for k in METRICS)
        if a.mode=='benchmark':
            if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
            row.update(previous=measure(old,a.device),accelerated=measure(run,a.device))
            row['median_time_reduction_percent']=100*(1-row['accelerated']['median_seconds']/row['previous']['median_seconds'])
            if a.device=='cuda':row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        records.append(row);print('UNCHANGED_ACCELERATED',origin,row,flush=True)
    if a.out:
        import pandas as pd
        assert not a.out.exists(),'Refuse to overwrite a previous candidate'
        a.out.parent.mkdir(parents=True,exist_ok=True)
        data=Data();df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:])
        df.to_csv(a.out,index=False);reloaded=pd.read_csv(a.out)
        assert reloaded.shape==(289,218) and reloaded.columns.tolist()==['timestamp',*data.columns]
        np.testing.assert_allclose(reloaded[data.columns],pred,rtol=1e-14,atol=1e-7)
    result={'records':records,'device':a.device,'status':'Unchanged accuracy, runtime optimization only',
            'scope':'Per-call history feature construction, tree + three old LSTMs + full fusion. Verified foundation forecast cache preloaded; foundation model inference excluded.',
            'timing':'3 warmups, 20 synchronized repetitions per method; cold time includes loading reference implementation for comparison',
            'source_sha256':{n:sha(ROOT/n) for n in ['inference.py','fast_pipeline.py','gpu_tree.py','speed.py']}}
    if a.out:result['output']={'file':str(a.out),'sha256':sha(a.out),'submitted':False}
    write_json(ROOT/f'runs/accelerated_{a.mode}_{a.device}.json',result)


if __name__=='__main__':
    if '--device' in sys.argv and sys.argv[sys.argv.index('--device')+1]=='cpu':main()
    else:
        with Budget(ROOT/'runs/budget.json','final'):main()
