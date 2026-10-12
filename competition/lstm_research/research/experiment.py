from pathlib import Path
from dataclasses import replace
import time
import gc
import numpy as np
import pandas as pd
import torch
from .common import ROOT, BASE, REFERENCE, BUDGET, DEV, AUDIT, FINAL, METRICS, Budget, Data, metrics, decision, reference, write_json, read_json, sha, code_hash, seed_all, sync
from .model import Config,Forecaster
from .data import Bank
from .train import train,identity,predict,load,infer
from .protocol import matrix,AMENDMENT,SOURCES

def register(data,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    manifest={'amendment':AMENDMENT,'sources':SOURCES,'matrix':[c.to_dict() for c in matrix()],
              'data':data.fingerprint,'code_sha256':code_hash()}
    path=out/'protocol.json'
    if path.exists():
        if read_json(path)!=manifest: raise ValueError('Registered protocol/code changed; use a separate run')
    else:
        if (out/'audit.json').exists() or (BASE/'runs/main/audit.json').exists(): raise RuntimeError('Audit already exposed before new registration')
        write_json(path,manifest)

def folds(data,cfg,out,device,epochs,budget):
    entries=[]
    for origin in DEV:
        dest=Path(out)/identity(cfg)/str(origin)
        s=train(data,cfg,origin,dest,device,epochs,budget)
        r=reference(data,origin)
        entries.append({'origin':origin,'directory':str(dest.resolve()),'scores':s['scores'],
                        'best_epoch':s['best_epoch'],'parameters':s['parameters'],'decision':decision(s['scores'],r)})
    return {'backend':'v2','id':identity(cfg),'config':cfg.to_dict(),'folds':entries,
            'rank_key':[float(np.mean([f['decision']['relative_mean'] for f in entries])),
                        max(f['decision']['worst_ratio'] for f in entries),entries[0]['parameters']]}

def search(data,out,device):
    out=Path(out); register(data,out)
    if (out/'frozen.json').exists(): raise RuntimeError('Already frozen')
    records=[]; failed=[]
    with Budget(BUDGET,'search') as budget:
        for cfg in matrix():
            try: records.append(folds(data,cfg,out/'search',device,15,budget))
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                failed.append({'config':cfg.to_dict(),'error':str(e),'stage':'screening'})
                gc.collect(); torch.cuda.empty_cache()
            write_json(out/'screening.json',sorted(records,key=lambda r:r['rank_key']))
            write_json(out/'failures.json',failed)
        recurrent=sorted([r for r in records if r['config']['kind'] in ['lstm','mlstm']],key=lambda r:r['rank_key'])
        extended=[]
        for row in recurrent[:4]:
            try: extended.append(folds(data,Config(**row['config']),out/'search',device,100,budget))
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                failed.append({'config':row['config'],'error':str(e),'stage':'extension'})
        if len(extended)<2: raise RuntimeError('Need at least two viable recurrent candidates')
        write_json(out/'extended.json',sorted(extended,key=lambda r:r['rank_key']))
        write_json(out/'failures.json',failed)

def stability(data,out,device):
    out=Path(out)
    if (out/'frozen.json').exists(): raise RuntimeError('Already frozen')
    candidates=[]
    with Budget(BUDGET,'stability') as budget:
        baseline=read_json(out/'extended.json')[0]
        ablations=[]
        for field in ['attention','revin','decomposition','spatial','multiscale','seasonal']:
            if baseline['config'][field]:
                cfg=replace(Config(**baseline['config']),name='confirm_without_'+field,**{field:False})
                row=folds(data,cfg,out/'ablations',device,100,budget); row['removed']=field; ablations.append(row)
                write_json(out/'ablations.json',{'reference':baseline,'ablations':ablations})
        for row in read_json(out/'extended.json')[:2]:
            replicas=[]
            for seed in [42,1903,2026]:
                cfg=replace(Config(**row['config']),seed=seed)
                replicas.append(folds(data,cfg,out/'search' if seed==42 else out/'replicas',device,100,budget))
            for mode,selected in [('single',replicas[:1]),('seed_mean',replicas)]:
                scores=[]
                for j,origin in enumerate(DEV):
                    p=np.mean([np.load(Path(rep['folds'][j]['directory'])/'prediction.npy') for rep in selected],axis=0)
                    s=metrics(data.values[origin:origin+289],p)
                    scores.append({'origin':origin,'scores':s,'decision':decision(s,reference(data,origin))})
                candidates.append({'backend':'v2','config':row['config'],'mode':mode,'replicas':selected,'folds':scores,
                    'rank_key':[float(np.mean([s['decision']['relative_mean'] for s in scores])),
                                max(s['decision']['worst_ratio'] for s in scores),row['rank_key'][2]*len(selected)]})
        # v1 underwent the original loss/seed/ablation protocol, using the same reference.
        old=read_json(BASE/'runs/main/candidates.json')
        for row in old:
            row['backend']='v1'
            candidates.append(row)
    write_json(out/'candidates.json',sorted(candidates,key=lambda r:r['rank_key']))

def freeze(data,out):
    out=Path(out); register(data,out)
    path=out/'frozen.json'
    if path.exists(): raise FileExistsError(path)
    chosen=read_json(out/'candidates.json')[0]
    members=[{'backend':chosen['backend'],'config':rep['config'],
              'epochs':int(np.median([f['best_epoch'] for f in rep['folds']]))} for rep in chosen['replicas']]
    from lstm_lab.core import code_hash as old_hash
    evidence={str(p.relative_to(out)):sha(p) for p in out.rglob('*.json') if p.name!='frozen.json'}
    f={'data':data.fingerprint,'code_sha256':code_hash(),'v1_code_sha256':old_hash(),'selected':chosen,'members':members,
       'reference_sha256':sha(REFERENCE/'manifest.json'),'evidence_hashes':evidence,
       'v1_candidates_sha256':sha(BASE/'runs/main/candidates.json'),'timestamp':time.time(),
       'audit_origin':AUDIT,'final_origin':FINAL,'audit_used_for_selection':False}
    write_json(path,f); return f

def verify(data,out):
    out=Path(out); f=read_json(out/'frozen.json')
    from lstm_lab.core import code_hash as old_hash
    if f['data']!=data.fingerprint or f['code_sha256']!=code_hash() or f['v1_code_sha256']!=old_hash(): raise ValueError('Frozen inputs/code changed')
    if f['reference_sha256']!=sha(REFERENCE/'manifest.json') or f['v1_candidates_sha256']!=sha(BASE/'runs/main/candidates.json'): raise ValueError('Comparison evidence changed')
    for p,h in f['evidence_hashes'].items():
        if sha(out/p)!=h: raise ValueError('Evidence changed: '+p)
    return f

def final(data,out,device):
    out=Path(out); f=verify(data,out)
    from lstm_lab.model import Config as OldConfig
    from lstm_lab.engine import train as old_train,checkpoint_prediction
    with Budget(BUDGET,'final') as budget:
        paths=[]
        for origin in [AUDIT,FINAL]:
            if origin==AUDIT and (out/'audit.json').exists(): continue
            if origin==FINAL and (out/'candidate.csv').exists(): continue
            predictions=[]; paths=[]
            for i,member in enumerate(f['members']):
                dest=out/'final_models'/str(origin)/str(i)
                if member['backend']=='v2':
                    cfg=Config(**member['config'])
                    train(data,cfg,origin,dest,device,member['epochs'],budget,fixed=True)
                    p=predict(data,dest/'best.pt',device)
                else:
                    if not (dest/'summary.json').exists():
                        old_train(data,OldConfig(**member['config']),origin,dest,device,member['epochs'],fixed_epochs=True,resume=dest.exists(),budget=budget)
                    p=checkpoint_prediction(data,dest/'best.pt',origin,device)
                predictions.append(p); paths.append({'backend':member['backend'],'path':str((dest/'best.pt').resolve())})
            p=np.mean(predictions,axis=0); np.save(out/f'frozen_prediction_{origin}.npy',p)
            if origin==AUDIT:
                score=metrics(data.values[origin:origin+289],p); ref=reference(data,origin)
                write_json(out/'audit.json',{'scores':score,'reference':ref,'decision':decision(score,ref),'read_once':True,'used_for_selection':False})
            else:
                frame=pd.DataFrame(p,columns=data.columns); frame.insert(0,'timestamp',data.timestamps[origin:origin+289])
                frame.to_csv(out/'candidate.csv',index=False)
                check=pd.read_csv(out/'candidate.csv')
                assert check.shape==(289,218) and check.columns.tolist()==['timestamp',*data.columns]
                assert np.isfinite(check[data.columns].to_numpy()).all() and (check[data.columns]>=0).all().all()
                write_json(out/'candidate_manifest.json',{'sha256':sha(out/'candidate.csv'),'frozen_sha256':sha(out/'frozen.json'),
                    'members':paths,'shape':[289,217],'submitted':False})
        if not (out/'benchmark.json').exists(): benchmark(data,out,device)

def benchmark(data,out,device):
    out=Path(out); members=read_json(out/'candidate_manifest.json')['members']
    from lstm_lab.engine import load_model as old_load,infer as old_infer
    from lstm_lab.model import Config as OldConfig,Windows
    sync(device); start=time.perf_counter()
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    entries=[]
    for member in members:
        model,saved=load(member['path'],data,device) if member['backend']=='v2' else old_load(member['path'],device,data)
        entries.append((member['backend'],model,saved))
    def run():
        predictions=[]
        for backend,model,saved in entries:
            if backend=='v2':
                bank=Bank(data,FINAL,Config(**saved['config']),device,saved['scaler'],True)
                predictions.append(infer(model,bank))
            else:
                ds=Windows(data.values,data.clock,FINAL,OldConfig(**saved['config']),True,saved['scaler'])
                predictions.append(old_infer(model,ds,device))
        return np.mean(predictions,axis=0)
    actual=run(); sync(device); cold=time.perf_counter()-start
    np.testing.assert_allclose(actual,np.load(out/f'frozen_prediction_{FINAL}.npy'),rtol=1e-5,atol=1.)
    for _ in range(3): run()
    elapsed=[]
    for _ in range(20):
        sync(device); start=time.perf_counter(); run(); sync(device); elapsed.append(time.perf_counter()-start)
    write_json(out/'benchmark.json',{'cold_model_load_features_first_forecast_seconds':cold,'cold_excludes_python_startup':True,
        'median_seconds':float(np.median(elapsed)),'p95_seconds':float(np.percentile(elapsed,95)),'warm_seconds':elapsed,
        'parameters':sum(sum(p.numel() for p in model.parameters()) for _,model,_ in entries),
        'weight_bytes':sum(Path(m['path']).stat().st_size for m in members),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
        'scope':'full 217x289 prediction; includes input feature construction and ensemble averaging'})
