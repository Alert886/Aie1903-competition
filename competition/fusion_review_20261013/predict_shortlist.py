"""Frozen shortlist after the user relaxed the every-interval acceptance requirement."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
import predict_balanced as p
from predict_balanced_dense import additional_dense

NAMES={'balanced':'log_quantile40_l15_n150_joint5','mean':'log_l1_l7_n300_spareM6'}

def expected(kind,origin):
    name=NAMES[kind]
    if kind=='balanced':
        if origin==1728:return np.load(p.DIVERSE/f'runs/final_predictions/{name}.npy')
        return np.load(p.DIVERSE/f'runs/{"development" if origin in p.DEV else "confirmation"}/{name}/{origin}.npy')
    if origin==1728:
        import pandas as pd
        return pd.read_csv(p.NEXT/f'runs/experimental_final/{name}_candidate.csv')[p.Data().columns].to_numpy()
    return np.load(p.NEXT/f'runs/{"refit" if origin in p.DEV else "confirmation"}/{name}/{origin}.npy')

def load(kind,origin,device):
    if kind=='mean':
        assert device=='cuda','The verified mean-priority fast entry point requires CUDA.'
        import fast_pipeline
        fast_pipeline.additional=additional_dense
        run,old=fast_pipeline.load(NAMES[kind],origin,device)
        base,_=p.baseline_load(origin,device)
        return run,base,old
    p.checked_recipe()  # Validate the common immutable freeze and source hashes.
    recipe=next(r for r in p.read_json(p.DIVERSE/'runs/frozen.json')['selected'] if r['name']==NAMES[kind])
    assert recipe['structure']=='joint5' and recipe['branch']=='log_quantile40_l15_n150'
    data=p.Data();history=data.values[:origin].copy()
    c,t=p.cache('chronos',origin),p.cache('timesfm',origin);rawp=.5*(c+t)
    past={o:p.raw(o) for o in {v[0] for v in p.matured(history,origin)[1].values()}}
    folder=p.DIVERSE/f'runs/trees/{recipe["branch"]}/{origin}';record=p.read_json(folder/'complete.json')
    assert p.sha(folder/'model.txt')==record['weight_sha256']
    tree=p.lgb.Booster(model_str=(folder/'model.txt').read_text(encoding='utf-8'))
    path=p.NEXT/f'runs/neural/{p.NEURAL}/seed42/{origin}/step0600.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['identity']['code']==p.neural.code_hash() and saved['identity']['origin']==origin
    assert saved['identity']['data']==data.fingerprint
    cfg=p.neural.Config(**saved['config']);model=p.neural.Model(cfg).to(device)
    model.load_state_dict(saved['state_dict']);model.eval()
    base_run,old=p.baseline_load(origin,device)
    if device=='cuda':
        from gpu_tree import GPUForest
        forest=GPUForest(tree);tree_run=forest.predict
    else:tree_run=lambda x:tree.predict(x,num_threads=4)
    def features(history):return additional_dense(history,origin,p.base_features(history,origin,c,t),rawp,past)
    from trees import extra
    x=features(history);np.testing.assert_array_equal(x,extra(history,origin))
    flat=x.reshape(-1,x.shape[-1]);d=tree_run(flat)
    np.testing.assert_allclose(d,tree.predict(flat,num_threads=4),rtol=1e-12,atol=1e-12)
    tree_p=np.maximum(np.expm1(np.log1p(rawp)+np.clip(d.reshape(289,217),-1,1)),0)
    np.testing.assert_allclose(tree_p,np.load(folder/'prediction.npy'),rtol=1e-12,atol=1e-7)
    changed=data.values.copy();changed[origin:]=123456789.
    np.testing.assert_array_equal(features(changed[:origin]),x)
    def run():
        base=base_run();fx=features(history)
        delta=tree_run(fx.reshape(-1,fx.shape[-1])).reshape(289,217)
        tree_pred=np.maximum(np.expm1(np.log1p(rawp)+np.clip(delta,-1,1)),0)
        with torch.inference_mode():
            cycle=torch.expm1(model(p.batch(data,origin,cfg,device)).clamp(0,23)).squeeze(0).T.double().cpu().numpy()
        return p.combine(base,tree_pred,cycle,recipe)
    return run,base_run,old

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','predict','benchmark'])
    parser.add_argument('--candidate',choices=list(NAMES),default='balanced')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--origins',type=int,nargs='+',default=[1728]);parser.add_argument('--out',type=Path)
    a=parser.parse_args();torch.set_num_threads(4);begin=time.perf_counter();rows=[]
    assert not a.out or (a.mode=='predict' and a.origins==[1728])
    for origin in a.origins:
        start=time.perf_counter();run,base,old=load(a.candidate,origin,a.device);pred=run()
        if a.device=='cuda':torch.cuda.synchronize()
        cold=time.perf_counter()-start;ref=expected(a.candidate,origin)
        np.testing.assert_allclose(pred,ref,rtol=2e-4 if a.device=='cpu' else 2e-6,atol=1 if a.device=='cpu' else .05)
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        row={'origin':origin,'max_abs_difference':float(np.abs(pred-ref).max()),'cold_seconds_including_verification':cold}
        if origin!=1728:
            y=p.Data().values[origin:origin+289];m=p.metrics(y,pred);b=p.metrics(y,p.current(origin))
            gain={k:100*(1-m[k]/b[k]) for k in p.METRICS};row['original_gain_percent']=gain
            assert np.mean(list(gain.values()))>0 and min(gain.values())>-2
        if a.mode=='benchmark':
            if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
            row.update(original_implementation=p.measure(old,a.device),accelerated_original=p.measure(base,a.device),candidate=p.measure(run,a.device))
            if a.device=='cuda':row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        rows.append(row);print('SHORTLIST',a.candidate,origin,{k:v for k,v in row.items() if not isinstance(v,dict)},flush=True)
    result={'candidate':NAMES[a.candidate],'device':a.device,'records':rows,'elapsed_seconds':time.perf_counter()-begin,
        'scope':'Per-call history feature construction and saved-weight fusion; verified foundation prediction caches preloaded, their inference excluded.',
        'source_sha256':{n:p.sha(p.HERE/n) for n in ['predict_shortlist.py','predict_balanced.py','predict_balanced_dense.py']}}
    if a.out:
        import pandas as pd
        assert not a.out.exists();data=p.Data();df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:])
        a.out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.out,index=False);r=pd.read_csv(a.out)
        assert r.shape==(289,218) and r.columns.tolist()==['timestamp',*data.columns]
        np.testing.assert_allclose(r[data.columns],pred,rtol=1e-14,atol=1e-7)
        result['output']={'sha256':p.sha(a.out),'file':str(a.out),'submitted':False}
    p.write_json(p.HERE/f'runs/shortlist_{a.candidate}_{a.mode}_{a.device}.json',result)

if __name__=='__main__':main()
