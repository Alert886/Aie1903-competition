"""Reconstruct the frozen five-metric candidate from saved weights, without refitting.

Foundation forecasts are hash-checked cached inputs. Their inference is excluded
from the timings. New tree and all LSTM branches are evaluated from saved weights.
"""
from pathlib import Path
import argparse, sys, time
import numpy as np
import torch
import lightgbm as lgb
HERE=Path(__file__).resolve().parent
NEXT=HERE.parent/'fusion_next'
BAL=HERE.parent/'fusion_balanced'
DIVERSE=BAL/'followup_diverse'
sys.path.insert(0,str(NEXT));sys.path.insert(0,str(BAL))
from support import Data, DEV, CONFIRM, METRICS, current, metrics, read_json, write_json, sha, raw
from common import cache, matured
from balanced import hats, NEURAL
from inference import load as baseline_load
from fast_pipeline import base_features, additional
from tradeoff_predict import batch
from stability_next import neural
from speed import measure

NAME='linear_l1_l7_n150_joint5'

def checked_recipe():
    frozen=read_json(DIVERSE/'runs/frozen.json')
    assert frozen['source_sha256']==sha(DIVERSE/'diverse_run.py')
    assert frozen['protocol_sha256']==sha(DIVERSE/'protocol.json')
    reg=read_json(DIVERSE/'protocol.json')
    assert reg['parent_source_sha256']==sha(BAL/'balanced.py')
    assert reg['tree_source_sha256']==sha(NEXT/'trees.py')
    recipe=next(r for r in frozen['selected'] if r['name']==NAME)
    assert recipe['structure']=='joint5' and recipe['branch']=='linear_l1_l7_n150'
    return recipe

def combine(base,tree,cycle,recipe):
    g=hats(base);columns=[]
    for pred in [tree,cycle]:
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pred)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        columns.extend([delta*g[...,j] for j in range(5)])
    columns.extend([base*g[...,j] for j in range(5)])
    return np.maximum(base+np.stack(columns,-1)@np.array(recipe['coefficients']),0)

def expected(origin):
    if origin==1728:return np.load(DIVERSE/f'runs/final_predictions/{NAME}.npy')
    return np.load(DIVERSE/f'runs/{"development" if origin in DEV else "confirmation"}/{NAME}/{origin}.npy')

def load(origin,device):
    recipe=checked_recipe();data=Data();history=data.values[:origin].copy()
    c,t=cache('chronos',origin),cache('timesfm',origin);rawp=.5*(c+t)
    past={o:raw(o) for o in {v[0] for v in matured(history,origin)[1].values()}}
    folder=DIVERSE/f'runs/trees/{recipe["branch"]}/{origin}'
    record=read_json(folder/'complete.json');assert sha(folder/'model.txt')==record['weight_sha256']
    tree=lgb.Booster(model_str=(folder/'model.txt').read_text(encoding='utf-8'))
    saved=torch.load(NEXT/f'runs/neural/{NEURAL}/seed42/{origin}/step0600.pt',map_location='cpu',weights_only=False)
    assert saved['identity']['code']==neural.code_hash() and saved['identity']['origin']==origin
    assert saved['identity']['data']==data.fingerprint
    cfg=neural.Config(**saved['config']);model=neural.Model(cfg).to(device)
    model.load_state_dict(saved['state_dict']);model.eval()
    base_run,old=baseline_load(origin,device)
    # Experimental native CPU tree backend; profiling found it slower than GPU.
    tree_run=lambda x:tree.predict(x,num_threads=4)
    def features(history):
        return additional(history,origin,base_features(history,origin,c,t),rawp,past)
    # Exact feature and tree semantics check, outside the timed loop.
    from trees import extra
    x=features(history);np.testing.assert_array_equal(x,extra(history,origin))
    fx=x.reshape(-1,x.shape[-1]);delta=tree_run(fx)
    np.testing.assert_allclose(delta,tree.predict(fx,num_threads=4),rtol=1e-12,atol=1e-12)
    tree_p=np.maximum((rawp+1)*(1+np.clip(delta.reshape(289,217),-.6,1))-1,0)
    np.testing.assert_allclose(tree_p,np.load(folder/'prediction.npy'),rtol=1e-12,atol=1e-7)
    # Suffix mutation: all constructed inputs see exactly the same past.
    changed=data.values.copy();changed[origin:]=123456789.
    np.testing.assert_array_equal(features(changed[:origin]),x)
    def run():
        base=base_run();fx=features(history)
        correction=tree_run(fx.reshape(-1,fx.shape[-1])).reshape(289,217)
        tree_pred=np.maximum((rawp+1)*(1+np.clip(correction,-.6,1))-1,0)
        with torch.inference_mode():
            cycle=torch.expm1(model(batch(data,origin,cfg,device)).clamp(0,23)).squeeze(0).T.double().cpu().numpy()
        return combine(base,tree_pred,cycle,recipe)
    return run,base_run,old

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','predict','benchmark'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--origins',type=int,nargs='+',default=[1728])
    parser.add_argument('--out',type=Path)
    a=parser.parse_args();torch.set_num_threads(4)
    assert not a.out or (a.mode=='predict' and a.origins==[1728])
    begin=time.perf_counter();rows=[]
    for origin in a.origins:
        start=time.perf_counter();run,base,old=load(origin,a.device);pred=run()
        if a.device=='cuda':torch.cuda.synchronize()
        cold=time.perf_counter()-start;ref=expected(origin)
        np.testing.assert_allclose(pred,ref,rtol=2e-4 if a.device=='cpu' else 2e-6,atol=1 if a.device=='cpu' else .05)
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        row={'origin':origin,'cold_load_and_first_prediction_including_verification_seconds':cold,
             'max_abs_difference':float(np.abs(pred-ref).max())}
        if origin!=1728:
            y=Data().values[origin:origin+289];m=metrics(y,pred);before=metrics(y,current(origin))
            gains={k:100*(1-m[k]/before[k]) for k in METRICS}
            assert min(gains.values())>0,('Reload must retain all five improvements',origin,gains)
            row['original_gain_percent']=gains
        if a.mode=='benchmark':
            if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
            row.update(original_implementation=measure(old,a.device),accelerated_original=measure(base,a.device),balanced=measure(run,a.device))
            if a.device=='cuda':row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        rows.append(row);print('BALANCED_RELOAD',origin,row,flush=True)
    result={'candidate':NAME,'device':a.device,'records':rows,'elapsed_seconds':time.perf_counter()-begin,
        'source_sha256':sha(__file__),'tree_backend':'native LightGBM CPU 4 threads','frozen_sha256':sha(DIVERSE/'runs/frozen.json'),
        'scope':'Per-call past feature construction and complete fusion (two trees, three old pure LSTMs, one cycle LSTM, frozen load gates). Foundation forecasts and their past caches are preloaded; their inference excluded.',
        'timing':'3 warmups, 20 synchronized repeats per method; single 5090, sequential methods.'}
    if a.out:
        import pandas as pd
        assert not a.out.exists(),'Preserve old candidate outputs'
        data=Data();df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:])
        a.out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.out,index=False)
        checked=pd.read_csv(a.out)
        assert checked.shape==(289,218) and checked.columns.tolist()==['timestamp',*data.columns]
        np.testing.assert_allclose(checked[data.columns],pred,rtol=1e-14,atol=1e-7)
        result['output']={'sha256':sha(a.out),'file':str(a.out),'submitted':False}
    write_json(HERE/f'runs/balanced_native_tree_{a.mode}_{a.device}.json',result)

if __name__=='__main__':main()
