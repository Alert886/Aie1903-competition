"""Same frozen predictions with vectorized seasonal features, unused features removed, GPU trees."""
import argparse,importlib.util,time
import torch
import lightgbm as lgb
from scipy.ndimage import uniform_filter1d
from support import *
from common import cache,matured
from gpu_tree import GPUForest
from finalize import check_frozen,apply_recipe
from finish import apply as previous_apply
from speed import measure


def season(history,origin):
    indexes=origin+np.arange(289)[:,None]-288*np.arange(1,origin//288+2)[None,:]
    valid=(indexes>=0)&(indexes<origin)
    logs=np.log(history[indexes.clip(0,origin-1)])
    geometric=np.exp((logs*valid[...,None]).sum(1)/valid.sum(1)[:,None])
    last=history[np.where(valid,indexes,-1).max(1)]
    return geometric,last


def base_features(history,origin,c,t):
    p=.5*(c+t);log=np.log1p(history);mu=log.mean(0);sd=np.maximum(log.std(0),.15)
    sg,sl=season(history,origin);sg=np.log1p(sg);sl=np.log1p(sl)
    phase=(origin+np.arange(289))%288/288*2*np.pi;b=lambda a:np.broadcast_to(a,p.shape);lp=np.log1p(p)
    columns=[lp,b(mu),b(sd),(lp-mu)/sd,np.log1p(c)-np.log1p(t),sg-lp,sl-lp,
        b(log[-12:].mean(0)-mu),b(log[-72:].mean(0)-mu),b(log[-288:].mean(0)-mu),
        b(log[-12:].std(0)),b(np.arange(289)[:,None]/288),b(np.arange(217)[None,:])]
    for k in [1,2,3]:columns.extend([b(np.sin(k*phase)[:,None]),b(np.cos(k*phase)[:,None])])
    return np.stack(columns,-1).astype('float32')


def additional(history,origin,base,p,past):
    log=np.log1p(history);lp=np.log1p(p);b=lambda a:np.broadcast_to(a,p.shape);cols=[base]
    for size in [3,13,37]:cols.append((uniform_filter1d(lp,size=size,axis=0,mode='nearest')-lp)[...,None])
    cols.append(np.gradient(lp,axis=0)[...,None])
    for count in [36,144,288]:
        for q in np.quantile(log[-count:],[.1,.5,.9],axis=0):cols.append(b(q)[...,None]-lp[...,None])
    bias=np.zeros(217);spread=np.zeros(217);relative=np.zeros(217)
    if origin>288:
        times,pairs=matured(history,origin)
        pred=np.stack([past[pairs[t][0]][pairs[t][1]] for t in times]);truth=history[times]
        errors=np.log1p(truth)-np.log1p(pred);bias=np.median(errors,axis=0);spread=np.std(errors,axis=0)
        w=np.sqrt(1/np.maximum(truth,1));relative=(w*errors).sum(0)/w.sum(0)
    for a in [bias,spread,relative]:cols.append(b(a)[...,None])
    return np.concatenate(cols,axis=-1).astype('float32')


def recurrent_batch(data,origin,cfg,scaler,device):
    assert cfg.transform=='log1p' and not cfg.seasonal and not cfg.seasonal_context
    raw=data.values[:origin];mu=np.asarray(scaler['mean']);sd=np.asarray(scaler['std'])
    z=(np.log1p(raw)-mu)/sd
    tt=lambda a:torch.tensor(a,device=device,dtype=torch.float32)
    history=tt(z[-cfg.lookback:]);clock=tt(data.clock[origin-cfg.lookback:origin])
    global_stats=tt(np.column_stack([z.mean(1),z.std(1)])[-cfg.lookback:])
    future=torch.cat([tt(data.clock[origin:origin+289]),(torch.arange(289,device=device,dtype=torch.float32)/288)[:,None]],-1)
    b={'x':history.T.contiguous(),'clock':clock[None].expand(217,-1,-1).contiguous(),
       'global':global_stats[None].expand(217,-1,-1).contiguous(),'cell':torch.arange(217,device=device),
       'mean':tt(mu),'std':tt(sd),'transform_scale':tt(scaler.get('transform_scale',np.ones(217))),
       'future':future[None].expand(217,-1,-1).contiguous()}
    if cfg.spatial:b['cross']=history[None].expand(217,-1,-1).contiguous()
    return b


def load(name,origin=1728,device='cuda',verify=True):
    assert device=='cuda'
    frozen=check_frozen();recipe=next(r['recipe'] for r in frozen['selected'] if r['name']==name)
    spec=importlib.util.spec_from_file_location('frozen_prior_gpu',PARENT/'predict_candidate.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    old,entries=prior.load(origin,device)
    from research.model import decode
    from research.data import Bank
    from trees import extra
    from cpu_models import features
    data=Data();history=data.values[:origin];c,t=cache('chronos',origin),cache('timesfm',origin);rawp=.5*(c+t)
    past={o:raw(o) for o in {v[0] for v in matured(history,origin)[1].values()}}
    oldtree=lgb.Booster(model_str=(PARENT/f'runs/final_models/{origin}/tree.txt').read_text(encoding='utf-8'))
    newtree=lgb.Booster(model_str=(ROOT/f'runs/selected_tree/{origin}/{recipe["member"]}.txt').read_text(encoding='utf-8'))
    first,saved,_=entries[0]
    for _,s,_ in entries:assert s['scaler']==saved['scaler']
    x=base_features(history,origin,c,t);xx=additional(history,origin,x,rawp,past)
    if verify:
        np.testing.assert_array_equal(x,features(history,origin));np.testing.assert_array_equal(xx,extra(history,origin))
        b=recurrent_batch(data,origin,first.cfg,saved['scaler'],device);reference=Bank(data,origin,first.cfg,device,saved['scaler'],True).batch(torch.arange(217,device=device),True)
        for key in b:assert torch.equal(b[key],reference[key]),key
    oldgpu,newgpu=GPUForest(oldtree),GPUForest(newtree)
    if verify:
        np.testing.assert_allclose(oldgpu.predict(x.reshape(-1,x.shape[-1])),oldtree.predict(x.reshape(-1,x.shape[-1]),num_threads=4),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(newgpu.predict(xx.reshape(-1,xx.shape[-1])),newtree.predict(xx.reshape(-1,xx.shape[-1]),num_threads=4),rtol=1e-12,atol=1e-12)
    reference_base=enhanced(origin);oldrecipe=read_json(PARENT/'runs/frozen.json')['selection']['coefficients']
    def run():
        batch=recurrent_batch(data,origin,first.cfg,saved['scaler'],device)
        with torch.inference_mode():
            lstm=np.mean([decode(model(batch).float(),batch,model.cfg).cpu().numpy().T.astype('float64') for model,_,_ in entries],axis=0)
        x=base_features(history,origin,c,t);xx=additional(history,origin,x,rawp,past)
        pold=np.maximum(np.expm1(np.log1p(rawp)+np.clip(oldgpu.predict(x.reshape(-1,x.shape[-1])).reshape(289,217),-1,1)),0)
        oldbase=previous_apply(reference_base,pold,lstm,oldrecipe)
        pnew=np.maximum(np.expm1(np.log1p(rawp)+np.clip(newgpu.predict(xx.reshape(-1,xx.shape[-1])).reshape(289,217),-1,1)),0)
        return apply_recipe(recipe,oldbase,pnew,origin)
    return run,old


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='log_l1_l7_n300_spareM6');p.add_argument('--origins',type=int,nargs='+',default=[1728]);p.add_argument('--benchmark',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);records=[]
    for o in args.origins:
        start=time.perf_counter();run,old=load(args.candidate,o);pred=run();torch.cuda.synchronize();cold=time.perf_counter()-start
        if o==1728:
            import pandas as pd
            expected=pd.read_csv(ROOT/f'runs/experimental_final/{args.candidate}_candidate.csv')[Data().columns].to_numpy()
        else:expected=np.load(ROOT/('runs/refit' if o in DEV else 'runs/confirmation')/args.candidate/f'{o}.npy')
        np.testing.assert_allclose(pred,expected,rtol=2e-6,atol=.05)
        row={'origin':o,'max_abs_difference':float(np.abs(pred-expected).max()),'verified_equal_features':True,'cold_including_audit_seconds':cold}
        if args.benchmark:row.update(old=measure(old,'cuda'),fast_candidate=measure(run,'cuda'))
        records.append(row);print('FAST_PIPELINE',o,row.get('max_abs_difference'),{k:row[k]['median_seconds'] for k in ['old','fast_candidate'] if k in row},flush=True)
    write_json(ROOT/'runs/fast_pipeline.json',{'records':records,'scope':'Per-call feature construction and complete fusion, verified static foundation forecasts preloaded; excludes their inference. CUDA tree traversal uses the same thresholds and leaf values, no quantization.'})


if __name__=='__main__':
    with Budget(ROOT/'runs/budget.json','final'):main()
