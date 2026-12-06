"""Predeclared search, stability, freeze and one-shot historical evaluation."""
from __future__ import annotations
import copy
import hashlib
import itertools
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from .core import DEV,AUDIT,FINAL,HORIZON,METRICS,Budget,metrics,ratios,decision,diagnostics,seasonal,sha,write_json,read_json,code_hash
from .model import Config,Windows
from .engine import train,checkpoint_prediction,load_model,infer,sync

def cfg_id(cfg):
    import json
    return cfg.model+'_'+hashlib.sha256(json.dumps(cfg.to_dict(),sort_keys=True).encode()).hexdigest()[:10]

def external_reference(data,directory,origin):
    directory=Path(directory)
    meta=read_json(directory/'manifest.json')
    if meta['data']!=data.fingerprint or meta['horizon']!=HORIZON: raise ValueError('External reference framing mismatch')
    p=directory/f'fusion_{origin}.npy'
    if meta['files'].get(p.name)!=sha(p): raise ValueError('External prediction hash mismatch')
    arr=np.load(p,allow_pickle=False)
    return metrics(data.values[origin:origin+HORIZON],arr)

def grid():
    for kind,L,h,n,lr in itertools.product(['basic','enhanced'],[144,288],[64,128],[1,2],[3e-4,1e-3]):
        yield Config(model=kind,lookback=L,hidden=h,layers=n,lr=lr)

def fit_folds(data,cfg,root,device,epochs,reference_dir,budget,resume=False):
    cid=cfg_id(cfg); records=[]
    for origin in DEV:
        ref=external_reference(data,reference_dir,origin)
        dest=Path(root)/cid/str(origin)
        summary=read_json(dest/'summary.json') if (dest/'summary.json').exists() else None
        if summary is None or (resume and summary['epochs_completed']<epochs):
            try:
                summary=train(data,cfg,origin,dest,device,epochs,reference=ref,resume=dest.exists(),budget=budget)
            except torch.cuda.OutOfMemoryError:
                # Batch changes are new, explicitly recorded configs; never hide changed runs.
                raise RuntimeError('GPU OOM: run failed without altering its identity; restart with a halved batch_size config')
        records.append({'origin':origin,'directory':str(dest),'scores':summary['scores'],
                        'reference':ref,'decision':decision(summary['scores'],ref),'best_epoch':summary['best_epoch'],
                        'parameters':summary['parameters']})
    return {'id':cid,'config':cfg.to_dict(),'folds':records,
            'rank_key':[float(np.mean([r['decision']['relative_mean'] for r in records])),
                        max(r['decision']['worst_ratio'] for r in records),records[0]['parameters']]}

def search(data,out,reference_dir,device):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen.json').exists(): raise RuntimeError('Already frozen; search cannot resume')
    # Fail before spending GPU time when a complete fair comparison is unavailable.
    for origin in DEV: external_reference(data,reference_dir,origin)
    rows=[]
    with Budget(out/'budget.json','search') as b:
        for cfg in grid():
            rows.append(fit_folds(data,cfg,out/'search',device,25,reference_dir,b))
            write_json(out/'screening.json',sorted(rows,key=lambda r:r['rank_key']))
        rows.sort(key=lambda r:r['rank_key']); top=[]
        for row in rows[:4]:
            top.append(fit_folds(data,Config(**row['config']),out/'search',device,100,reference_dir,b,resume=True))
        write_json(out/'extended.json',sorted(top,key=lambda r:r['rank_key']))

def baselines(data,out,reference_dir,device):
    out=Path(out)
    with Budget(out/'budget.json','baseline') as b:
        result=fit_folds(data,Config(model='linear'),out/'linear',device,100,reference_dir,b)
    write_json(out/'linear.json',result)

def stability(data,out,reference_dir,device):
    out=Path(out)
    if (out/'frozen.json').exists(): raise RuntimeError('Already frozen')
    winners=read_json(out/'extended.json')
    with Budget(out/'budget.json','stability') as b:
        # Compare the two loss choices on the best architecture, then choose two.
        alternatives=winners.copy()
        cfg=Config(**winners[0]['config']); cfg.loss='balanced'
        alternatives.append(fit_folds(data,cfg,out/'stability',device,100,reference_dir,b))
        alternatives.sort(key=lambda r:r['rank_key']); finalists=alternatives[:2]
        candidates=[]
        for result in finalists:
            replicas=[]
            for seed in [42,1903,2026]:
                cfg=Config(**result['config']); cfg.seed=seed
                # Keep the chosen epoch policy explicit; repeated seeds use development folds only.
                replicas.append(fit_folds(data,cfg,out/'replicas',device,100,reference_dir,b))
            for mode,selected in [('single',replicas[:1]),('seed_mean',replicas)]:
                fold_rows=[]
                for j,origin in enumerate(DEV):
                    pred=np.mean([np.load(Path(r['folds'][j]['directory'])/'prediction.npy') for r in selected],axis=0)
                    score=metrics(data.values[origin:origin+HORIZON],pred); ref=external_reference(data,reference_dir,origin)
                    fold_rows.append({'origin':origin,'scores':score,'decision':decision(score,ref)})
                candidates.append({'config':result['config'],'mode':mode,'replicas':selected,'folds':fold_rows,
                                   'rank_key':[float(np.mean([x['decision']['relative_mean'] for x in fold_rows])),
                                               max(x['decision']['worst_ratio'] for x in fold_rows),
                                               selected[0]['folds'][0]['parameters']*len(selected)]})
        # Paired one-change ablations at the best enhanced hyperparameters.
        enhanced=next((r for r in alternatives if r['config']['model']=='enhanced'),None)
        if enhanced is None:
            enhanced=next(r for r in read_json(out/'screening.json') if r['config']['model']=='enhanced')
        enhanced=fit_folds(data,Config(**enhanced['config']),out/'ablations',device,100,reference_dir,b)
        ablations=[]
        for field in ['time_features','cell_embedding','seasonal_residual','global_features']:
            cfg=Config(**enhanced['config']); setattr(cfg,field,False)
            r=fit_folds(data,cfg,out/'ablations',device,100,reference_dir,b); r['removed']=field; ablations.append(r)
        write_json(out/'ablations.json',{'reference':enhanced,'ablations':ablations})
        write_json(out/'candidates.json',sorted(candidates,key=lambda r:r['rank_key']))

def freeze(data,out,reference_dir):
    out=Path(out); path=out/'frozen.json'
    if path.exists(): raise FileExistsError(path)
    selected=read_json(out/'candidates.json')[0]
    members=[]
    for rep in selected['replicas']:
        epochs=int(np.median([r['best_epoch'] for r in rep['folds']]))
        members.append({'config':rep['config'],'epochs':epochs})
    # All available compared models are frozen now; none may be chosen on audit.
    hashes={str(p.relative_to(out)):sha(p) for p in out.rglob('*.json') if p.name not in ('budget.json','frozen.json')}
    frozen={'data':data.fingerprint,'code_sha256':code_hash(),'selected':selected,'members':members,
            'audit_origin':AUDIT,'final_origin':FINAL,'reference_manifest_sha256':sha(Path(reference_dir)/'manifest.json'),
            'evidence_hashes':hashes,'timestamp':time.time(),
            'limitations':['Historical data were previously inspected.','Development folds overlap.','Audit starts 5 minutes before official clock.']}
    write_json(path,frozen)
    return frozen

def verify_frozen(data,out,reference_dir):
    out=Path(out); f=read_json(out/'frozen.json')
    if f['data']!=data.fingerprint or f['code_sha256']!=code_hash(): raise ValueError('Frozen data/code changed')
    if f['reference_manifest_sha256']!=sha(Path(reference_dir)/'manifest.json'): raise ValueError('Reference changed after freeze')
    for p,h in f['evidence_hashes'].items():
        if sha(out/p)!=h: raise ValueError('Frozen evidence changed: '+p)
    return f

def final_stage(data,out,reference_dir,device):
    out=Path(out); f=verify_frozen(data,out,reference_dir)
    with Budget(out/'budget.json','final') as b:
        for origin in [AUDIT,FINAL]:
            if origin==AUDIT and (out/'audit.json').exists(): continue
            if origin==FINAL and (out/'candidate.csv').exists(): continue
            preds=[]
            for member in f['members']:
                cfg=Config(**member['config']); dest=out/'final_models'/str(origin)/cfg_id(cfg)
                if not (dest/'summary.json').exists():
                    train(data,cfg,origin,dest,device,member['epochs'],fixed_epochs=True,resume=dest.exists(),budget=b)
                preds.append(checkpoint_prediction(data,dest/'best.pt',origin,device))
            pred=np.mean(preds,axis=0)
            np.save(out/f'frozen_prediction_{origin}.npy',pred)
            if origin==AUDIT:
                score=metrics(data.values[origin:origin+HORIZON],pred)
                ref=external_reference(data,reference_dir,origin)
                write_json(out/'audit.json',{'scores':score,'reference':ref,'decision':decision(score,ref),
                                             'diagnostics':diagnostics(data.values[origin:origin+HORIZON],pred),
                                             'read_once':True,'used_for_selection':False})
            else:
                frame=pd.DataFrame(pred,columns=data.columns); frame.insert(0,'timestamp',data.timestamps[origin:origin+HORIZON])
                frame.to_csv(out/'candidate.csv',index=False)
                check=pd.read_csv(out/'candidate.csv')
                assert check.shape==(289,218) and check.columns.tolist()==['timestamp',*data.columns]
                assert np.isfinite(check[data.columns].to_numpy()).all() and (check[data.columns]>=0).all().all()
                write_json(out/'candidate_manifest.json',{'sha256':sha(out/'candidate.csv'),'frozen_sha256':sha(out/'frozen.json'),
                                                         'submitted':False,'shape':[289,217]})
        checkpoints=[out/'final_models'/str(FINAL)/cfg_id(Config(**m['config']))/'best.pt' for m in f['members']]
        if not (out/'benchmark.json').exists():
            benchmark(data,checkpoints,device,out/'benchmark.json')

def benchmark(data,checkpoints,device,out):
    sync(device); t=time.perf_counter(); entries=[]
    if str(device).startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    for p in checkpoints:
        m,s=load_model(p,device,data); cfg=Config(**s['config'])
        entries.append((m,s,cfg))
    def run():
        return np.mean([infer(m,Windows(data.values,data.clock,s['origin'],cfg,True,s['scaler']),device,cfg.batch_size)
                        for m,s,cfg in entries],axis=0)
    run(); sync(device); cold=time.perf_counter()-t
    for _ in range(3): run()
    timings=[]
    for _ in range(20):
        sync(device); t=time.perf_counter(); run(); sync(device); timings.append(time.perf_counter()-t)
    result={'device':device,'cold_model_load_features_first_forecast_seconds':cold,
            'cold_excludes_python_startup':True,'warm_seconds':timings,'median_seconds':float(np.median(timings)),
            'p95_seconds':float(np.percentile(timings,95)), 'parameters':sum(sum(p.numel() for p in m.parameters()) for m,_,_ in entries),
            'weight_bytes':sum(Path(p).stat().st_size for p in checkpoints),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
            'scope':'checkpoint load plus first forecast (cold); feature construction and full 217x289 forecast (warm)'}
    write_json(out,result); return result
