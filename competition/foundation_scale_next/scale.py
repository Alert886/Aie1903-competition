"""Pinned Chronos input-scale experiment. No external forecasts enter pure LSTM."""
from pathlib import Path
import argparse, json, os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parent; PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'fusion_mean_next'))
import mean_run as known
import numpy as np
import pandas as pd
from scipy.optimize import minimize
b=known.b
QUANTILES=[.35,.45,.55]

def variants():
    return [dict(name=f'{t}_c{c}_q{int(q*100)}',transform=t,context=c,quantile=q)
            for t in ['raw','log1p','asinh'] for c in [288,2048] for q in QUANTILES]

def register():
    assert not (ROOT/'protocol.json').exists()
    checkpoint=b.read(ROOT/'checkpoint_manifest.json')
    b.write(ROOT/'protocol.json',dict(created_unix=time.time(),source_sha256=b.sha(__file__),
        checkpoint=checkpoint,data=b.Data().fingerprint,development=b.DEV,confirmation=b.CONFIRM,
        variants=variants(),objectives=['mean','weakest'],maximum_configs=36,maximum_frozen=2,
        transform='raw; log1p; asinh divided by per-cell prefix mean. Inverse monotone transform on each quantile. Prefix only.',
        foundation='Chronos-2 pinned public weights, cross_learning=False, sin/cos clock covariates. Hybrid only.',
        gate='Five smooth predicted-load groups, member weights [0,.4], calibration [-.02,.02], delta log-clipped +/-log(1.5). L2 penalty .01.',
        constraints='Five DEV mean error ratios <=.99995; each fold metric <=1.01 vs both current and strong.',
        selection='Freeze max weakest metric (rounded to 1e-5 percentage points, tie by mean) and max overall mean among feasible majority-improving DEV variants/objectives. If no feasible, stop without confirmation.',
        stop='No confirmation-driven coefficient refit or new variant. Historical windows repeatedly exposed; not blind validation.',
        reference_hashes={str(o):{k:b.sha(known.paths(o)[k]) for k in ['current','strong']} for o in b.ALL+[1728]}))

def transform_prefix(data,origin,kind,context):
    start=max(0,origin-context);values=data.values[start:origin].astype('float64').copy()
    scale=np.maximum(data.values[:origin].mean(0),1.)
    if kind=='log1p':values=np.log1p(values)
    elif kind=='asinh':values=np.arcsinh(values/scale)
    else:assert kind=='raw'
    return start,values,scale

def inverse(values,kind,scale):
    if kind=='log1p':values=np.expm1(values)
    elif kind=='asinh':values=np.sinh(values)*scale
    return np.maximum(values,0)

def verify_prefix():
    from copy import deepcopy
    data=b.Data();rows=[]
    for origin in b.ALL:
        altered=deepcopy(data);altered.values[origin:]=1e12
        for t in ['raw','log1p','asinh']:
            for context in [288,2048]:
                before=transform_prefix(data,origin,t,context);after=transform_prefix(altered,origin,t,context)
                assert before[0]==after[0]
                np.testing.assert_array_equal(before[1],after[1]);np.testing.assert_array_equal(before[2],after[2])
                np.testing.assert_allclose(inverse(before[1],t,before[2]),data.values[before[0]:origin],rtol=1e-12,atol=1e-7)
        rows.append(dict(origin=origin,prefix_only=True,all_289_future_covariates='clock only',last_future_timestamp=str(data.timestamps[origin+288])))
    b.write(ROOT/'runs/prefix_checks.json',rows)

def predict(stage):
    import torch
    from chronos import Chronos2Pipeline
    reg=b.read(ROOT/'protocol.json');assert reg['source_sha256']==b.sha(__file__)
    assert reg['data']==b.Data().fingerprint
    for filename in ['config.json','model.safetensors']:
        assert b.sha(ROOT/'checkpoint'/filename)==reg['checkpoint']['files'][filename]
    if stage=='development':chosen=reg['variants'];origins=b.DEV
    else:
        frozen=b.read(ROOT/'runs/frozen.json');assert frozen['source_sha256']==b.sha(__file__)
        chosen=[r['variant'] for r in frozen['selected']];origins=b.CONFIRM+[1728]
        if not chosen:return
    torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    data=b.Data();start_total=time.perf_counter();rows=[]
    pipeline=Chronos2Pipeline.from_pretrained(str(ROOT/'checkpoint'),device_map='cuda',local_files_only=True)
    pairs=sorted({(c['transform'],c['context']) for c in chosen})
    for origin in origins:
        for kind,context in pairs:
            needed=[c for c in chosen if c['transform']==kind and c['context']==context]
            paths=[ROOT/f"runs/raw/{c['name']}/{origin}.npy" for c in needed]
            if all(p.exists() and p.with_suffix('.json').exists() and b.read(p.with_suffix('.json')).get('sha256')==b.sha(p)
                   and b.read(p.with_suffix('.json')).get('protocol_sha256')==b.sha(ROOT/'protocol.json') for p in paths):continue
            begin,values,scale=transform_prefix(data,origin,kind,context)
            parts={q:[] for q in QUANTILES};start=time.perf_counter()
            for first in range(0,217,32):
                cols=data.columns[first:first+32];frames=[];futures=[]
                for c,name in enumerate(cols,first):
                    frames.append(pd.DataFrame(dict(id=name,timestamp=data.timestamps[begin:origin],target=values[:,c],
                        sin_tod=data.clock[begin:origin,0],cos_tod=data.clock[begin:origin,1])))
                    futures.append(pd.DataFrame(dict(id=name,timestamp=data.timestamps[origin:origin+289],
                        sin_tod=data.clock[origin:origin+289,0],cos_tod=data.clock[origin:origin+289,1])))
                pred=pipeline.predict_df(pd.concat(frames),future_df=pd.concat(futures),prediction_length=289,
                    quantile_levels=QUANTILES,id_column='id',timestamp_column='timestamp',target='target',
                    context_length=context,batch_size=96,cross_learning=False)
                for q in QUANTILES:
                    key=str(q) if str(q) in pred else q
                    arr=pred.pivot(index='timestamp',columns='id',values=key).reindex(index=data.timestamps[origin:origin+289],columns=cols).to_numpy(dtype='float64')
                    parts[q].append(inverse(arr,kind,scale[first:first+len(cols)]))
            torch.cuda.synchronize()
            for c,path in zip(needed,paths):
                arr=np.concatenate(parts[c['quantile']],axis=1)
                assert arr.shape==(289,217) and np.isfinite(arr).all() and (arr>=0).all()
                path.parent.mkdir(parents=True,exist_ok=True);np.save(path,arr)
                b.write(path.with_suffix('.json'),dict(origin=origin,variant=c,sha256=b.sha(path),protocol_sha256=b.sha(ROOT/'protocol.json')))
            rows.append(dict(origin=origin,transform=kind,context=context,seconds=time.perf_counter()-start))
            b.write(ROOT/f'runs/{stage}_timing_partial.json',rows)
            print('FOUNDATION',stage,origin,kind,context,rows[-1]['seconds'],flush=True)
    torch.cuda.synchronize()
    b.write(ROOT/f'runs/{stage}_timing.json',dict(rows=rows,total_seconds=time.perf_counter()-start_total,
        peak_vram_bytes=torch.cuda.max_memory_allocated(),gpu='RTX 5090',includes_load=True))

def design(variant,origin):
    base=known.load(origin)['current'];path=ROOT/f"runs/raw/{variant['name']}/{origin}.npy"
    meta=b.read(path.with_suffix('.json'));assert meta['sha256']==b.sha(path) and meta['protocol_sha256']==b.sha(ROOT/'protocol.json')
    pred=np.load(path);hats=b.hats(base)
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(pred)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    return base,np.concatenate([delta[...,None]*hats,base[...,None]*hats],axis=-1)

def search():
    assert not (ROOT/'runs/frozen.json').exists();reg=b.read(ROOT/'protocol.json');assert reg['source_sha256']==b.sha(__file__)
    data=b.Data();y=np.stack([data.values[o:o+289] for o in b.DEV]);rows=[]
    refs={k:np.array([[b.metrics(y[i],known.load(o)[k])[m] for m in b.METRICS] for i,o in enumerate(b.DEV)]) for k in ['current','strong']}
    factor=refs['current']/refs['strong']
    for variant in reg['variants']:
        designs=[design(variant,o) for o in b.DEV];base=np.stack([a for a,d in designs]);d=np.stack([d for a,d in designs]);scores=b.Scores(y,base,d,refs['current'])
        for objective in ['mean','weakest']:
            robust=objective=='weakest'
            def fun(x):
                r,g=scores(x[:10]);penalty=.01*np.mean(x[:10]**2);pg=.02*x[:10]/10
                if robust:return -x[10]+penalty,np.r_[pg,-1.]
                return r.mean()+penalty,g.mean((0,1))+pg
            def con(x):
                r,g=scores(x[:10]);margin=x[10] if robust else .00005
                return np.r_[1-margin-r.mean(0),(1.01-r).ravel(),(1.01-r*factor).ravel()]
            def jac(x):
                r,g=scores(x[:10]);j=np.concatenate([-g.mean(0),-g.reshape(-1,10),-(g*factor[...,None]).reshape(-1,10)])
                if robust:j=np.column_stack([j,np.r_[-np.ones(5),np.zeros(j.shape[0]-5)]])
                return j
            bounds=[(0,.4)]*5+[(-.02,.02)]*5+([(.00005,.05)] if robust else [])
            opt=minimize(fun,np.r_[np.zeros(10),.00005] if robust else np.zeros(10),jac=True,method='SLSQP',bounds=bounds,
                constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=180,ftol=1e-10))
            name=variant['name']+'_'+objective
            ps={o:np.maximum(base[i]+d[i]@opt.x[:10],0) for i,o in enumerate(b.DEV)};folder=ROOT/f"runs/development/{name}";folder.mkdir(parents=True,exist_ok=True)
            for o,p in ps.items():np.save(folder/f'{o}.npy',p)
            row=known.report(ps,b.DEV);row.update(name=name,variant=variant,objective=objective,coefficients=opt.x[:10].tolist(),feasible=bool(con(opt.x).min()>=-1e-7),optimizer_success=bool(opt.success),optimizer_message=str(opt.message))
            row['raw_development']=known.report({o:np.load(ROOT/f"runs/raw/{variant['name']}/{o}.npy") for o in b.DEV},b.DEV)
            rows.append(row);b.write(folder/'result.json',row);b.write(ROOT/'runs/screen.json',rows)
            print('SCALE_DEV',row['name'],row['current']['mean_gain_percent'],row['current']['weakest_mean_metric_gain_percent'],row['feasible'],flush=True)
    eligible=[r for r in rows if r['feasible'] and r['eligible_mean_rule']]
    selected=[]
    if eligible:
        a=max(eligible,key=lambda r:(round(r['current']['weakest_mean_metric_gain_percent'],5),r['current']['mean_gain_percent']));z=max(eligible,key=lambda r:r['current']['mean_gain_percent']);selected=[a]+([z] if a['name']!=z['name'] else [])
    b.write(ROOT/'runs/frozen.json',dict(selected=selected,source_sha256=b.sha(__file__),protocol_sha256=b.sha(ROOT/'protocol.json'),created_unix=time.time(),no_confirmation_if_empty=True))
    print('SCALE_FROZEN',[r['name'] for r in selected],flush=True)

def confirm():
    assert not (ROOT/'runs/confirmation.json').exists();frozen=b.read(ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==b.sha(__file__) and frozen['protocol_sha256']==b.sha(ROOT/'protocol.json')
    rows=[];data=b.Data()
    for recipe in frozen['selected']:
        ps={}
        for origin in b.ALL+[1728]:
            base,d=design(recipe['variant'],origin);pred=np.maximum(base+d@np.array(recipe['coefficients']),0)
            assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
            if origin in b.DEV:np.testing.assert_array_equal(pred,np.load(ROOT/f"runs/development/{recipe['name']}/{origin}.npy"))
            folder=ROOT/f"runs/final/{recipe['name']}";folder.mkdir(parents=True,exist_ok=True);np.save(folder/f'{origin}.npy',pred);ps[origin]=pred
        df=pd.DataFrame(ps[1728],columns=data.columns);df.insert(0,'timestamp',data.timestamps[1728:]);df.to_csv(folder/'candidate.csv',index=False)
        row=dict(name=recipe['name'],all_six=known.report(ps,b.ALL),confirmation_only=known.report(ps,b.CONFIRM),csv_sha256=b.sha(folder/'candidate.csv'))
        rows.append(row);print('SCALE_CONFIRM',recipe['name'],row['all_six']['current'],flush=True)
    b.write(ROOT/'runs/confirmation.json',dict(results=rows,frozen_sha256=b.sha(ROOT/'runs/frozen.json'),historical_not_blind=True,submitted=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['register','verify_prefix','predict','search','confirm']);parser.add_argument('--stage',choices=['development','confirmation'],default='development');a=parser.parse_args()
    if a.command=='predict':predict(a.stage)
    else:globals()[a.command]()
