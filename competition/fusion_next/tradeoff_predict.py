"""Reproduce the explicitly labelled four-metric trade-off candidate; never refit."""
import argparse,time
from stability_next import neural,checked_selection
from support import *
import torch
from inference import load as load_baseline
from finalize import apply_recipe
from speed import measure


def batch(data,origin,cfg,device):
    raw=data.values[:origin];log=np.log1p(raw)
    tt=lambda a:torch.tensor(a,device=device,dtype=torch.float32)
    mu=tt(log.mean(0));sd=tt(np.maximum(log.std(0),.15))
    z=(torch.log1p(tt(raw))-mu)/sd
    return {'x':z[-cfg.lookback:].T[None],'clock':tt(data.clock[origin-cfg.lookback:origin])[None],
        'past_phase':(torch.arange(origin-cfg.lookback,origin,device=device)%288)[None],
        'future_phase':(torch.arange(origin,origin+289,device=device)%288)[None],'mu':mu,'sd':sd}


def load(origin,device,verify=True):
    selected=checked_selection();recipe=selected['recipe'];name,step=recipe['member'].split('@')
    path=ROOT/f'runs/neural/{name}/seed42/{origin}/step{int(step):04}.pt'
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['identity']['code']==neural.code_hash() and saved['identity']['origin']==origin
    assert saved['identity']['data']==Data().fingerprint
    cfg=neural.Config(**saved['config']);model=neural.Model(cfg).to(device);model.load_state_dict(saved['state_dict']);model.eval()
    baseline,old=load_baseline(origin,device);data=Data()
    if verify:
        expected=neural.Bank(data,origin,cfg,device,False).batch(None,True);b=batch(data,origin,cfg,device)
        for k in b:assert torch.equal(b[k],expected[k]),k
    def run():
        base=baseline()
        with torch.inference_mode():aux=torch.expm1(model(batch(data,origin,cfg,device)).clamp(0,23)).squeeze(0).T.double().cpu().numpy()
        return apply_recipe(recipe,base,aux,origin)
    return run,old


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--origins',type=int,nargs='+',default=[1728]);p.add_argument('--benchmark',action='store_true');p.add_argument('--out',type=Path)
    a=p.parse_args();torch.set_num_threads(4);records=[]
    assert not a.out or a.origins==[1728]
    for o in a.origins:
        start=time.perf_counter();run,old=load(o,a.device);pred=run()
        if a.device=='cuda':torch.cuda.synchronize()
        expected=np.load(ROOT/f'runs/tradeoff/seed42/{o}.npy')
        np.testing.assert_allclose(pred,expected,rtol=2e-4 if a.device=='cpu' else 2e-6,atol=1 if a.device=='cpu' else .05)
        row={'origin':o,'maximum_absolute_difference':float(np.abs(pred-expected).max()),'cold_seconds':time.perf_counter()-start}
        if a.benchmark:
            if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
            row.update(previous=measure(old,a.device),tradeoff=measure(run,a.device))
            row['median_time_reduction_percent']=100*(1-row['tradeoff']['median_seconds']/row['previous']['median_seconds'])
            if a.device=='cuda':row['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        records.append(row);print('TRADEOFF_RELOAD',o,{k:v for k,v in row.items() if k not in ['previous','tradeoff']},flush=True)
    if a.out:
        import pandas as pd
        assert not a.out.exists();data=Data();f=pd.DataFrame(pred,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:])
        assert f.shape==(289,218) and np.isfinite(pred).all() and (pred>=0).all()
        a.out.parent.mkdir(parents=True,exist_ok=True);f.to_csv(a.out,index=False)
    write_json(ROOT/f'runs/tradeoff_reload_{a.device}.json',{'records':records,
        'scope':'Full feature construction and fusion (old tree + three old LSTMs + new cycle LSTM + calibration). Foundation prediction cache preloaded; foundation inference excluded.',
        'status':'Experimental trade-off meeting four improved metrics in every historical interval; not an across-the-board improvement.',
        'source_sha256':{n:sha(ROOT/n) for n in ['tradeoff_predict.py','inference.py','fast_pipeline.py','gpu_tree.py','speed.py']}})


if __name__=='__main__':
    if '--device' in sys.argv and sys.argv[sys.argv.index('--device')+1]=='cpu':main()
    else:
        with Budget(ROOT/'runs/budget.json','final'):main()
