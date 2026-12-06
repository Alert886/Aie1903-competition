from pathlib import Path
from dataclasses import replace
import gc,time,json
import numpy as np
import pandas as pd
import torch
from .common import ROOT,BASE,PREVIOUS,REFERENCE,BUDGET,DEV,AUDIT,FINAL,METRICS,Budget,metrics,decision,reference,write_json,read_json,sha,code_hash,sync
from .model import Config
from .data import Bank
from .train import train,identity,predict,load,infer
from .protocol import matrix,AMENDMENT

def register(data,out,configs):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    manifest={'amendment':AMENDMENT,'matrix':[c.to_dict() for c in configs],
              'data':data.fingerprint,'code_sha256':code_hash(),
              'previous_frozen_sha256':sha(PREVIOUS/'runs/main/frozen.json'),
              'previous_audit_sha256':sha(PREVIOUS/'runs/main/audit.json')}
    path=out/'protocol.json'
    if path.exists():
        if read_json(path)!=manifest: raise ValueError('Registered code or inputs changed')
    else: write_json(path,manifest)
    for cfg in configs: write_json(ROOT/'configs'/f'{cfg.name}_seed{cfg.seed}.json',cfg.to_dict())

def folds(data,cfg,out,device,epochs,budget):
    entries=[]
    for origin in DEV:
        dest=Path(out)/identity(cfg)/str(origin)
        s=train(data,cfg,origin,dest,device,epochs,budget)
        entries.append({'origin':origin,'directory':str(dest.resolve()),'scores':s['scores'],
                        'best_epoch':s['best_epoch'],'parameters':s['parameters'],
                        'decision':decision(s['scores'],reference(data,origin))})
    return {'config':cfg.to_dict(),'id':identity(cfg),'folds':entries,
            'rank_key':[float(np.mean([f['decision']['relative_mean'] for f in entries])),
                        max(f['decision']['worst_ratio'] for f in entries),entries[0]['parameters']]}

def search(data,out,device,configs=None):
    out=Path(out); configs=configs or matrix(); register(data,out,configs)
    if (out/'frozen.json').exists(): raise ValueError('Frozen')
    records=[]; failed=[]
    with Budget(BUDGET,'search') as budget:
        for cfg in configs:
            try: records.append(folds(data,cfg,out/'search',device,20,budget))
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as e:
                failed.append({'config':cfg.to_dict(),'error':str(e)})
                gc.collect()
                if device=='cuda': torch.cuda.empty_cache()
            write_json(out/'screening.json',sorted(records,key=lambda r:r['rank_key']))
            write_json(out/'failures.json',failed)
        extended=[]
        for row in sorted(records,key=lambda r:r['rank_key'])[:4]:
            extended.append(folds(data,Config(**row['config']),out/'search',device,80,budget))
            write_json(out/'extended.json',sorted(extended,key=lambda r:r['rank_key']))

def candidate(data,members,dev_predictions,name,parameters):
    rows=[]
    for origin,p in zip(DEV,dev_predictions):
        score=metrics(data.values[origin:origin+289],p)
        rows.append({'origin':origin,'scores':score,'decision':decision(score,reference(data,origin))})
    return {'name':name,'members':members,'folds':rows,
            'rank_key':[float(np.mean([r['decision']['relative_mean'] for r in rows])),
                        max(r['decision']['worst_ratio'] for r in rows),parameters]}

def stability(data,out,device,extra_roots=()):
    out=Path(out)
    if (out/'frozen.json').exists(): raise ValueError('Frozen')
    rows=read_json(out/'extended.json')
    for p in extra_roots: rows.extend(read_json(Path(p)/'extended.json'))
    rows=sorted(rows,key=lambda r:r['rank_key'])
    results=[]; ensembles=[]
    with Budget(BUDGET,'stability') as budget:
        for row in rows[:2]:
            replicas=[]
            for seed in [42,1903,2026]:
                cfg=replace(Config(**row['config']),seed=seed)
                # Seed 42 reuses the selected registered search directory.
                origin_parent=Path(row['folds'][0]['directory']).parent.parent
                rep=folds(data,cfg,origin_parent if seed==42 else out/'replicas',device,80,budget)
                replicas.append(rep)
            for count in [1,3]:
                selected=replicas[:count]
                preds=[np.mean([np.load(Path(rep['folds'][j]['directory'])/'prediction.npy') for rep in selected],axis=0) for j in range(3)]
                members=[{'backend':'v3','config':rep['config'],'epochs':int(np.median([r['best_epoch'] for r in rep['folds']]))} for rep in selected]
                item=candidate(data,members,preds,row['config']['name']+f'_seeds{count}',row['rank_key'][2]*count)
                results.append(item)
                if count==3: ensembles.append((item,preds))
                write_json(out/'candidates.json',sorted(results,key=lambda r:r['rank_key']))
        if len(ensembles)==2:
            members=ensembles[0][0]['members']+ensembles[1][0]['members']
            predictions=[(a+b)/2 for a,b in zip(ensembles[0][1],ensembles[1][1])]
            results.append(candidate(data,members,predictions,'two_structure_six_seed_mean',sum(x[0]['rank_key'][2] for x in ensembles)))
    old=read_json(PREVIOUS/'runs/main/frozen.json')
    results.append({'name':'previous_v2_frozen','members':old['members'],'folds':old['selected']['folds'],
                    'rank_key':old['selected']['rank_key']})
    write_json(out/'candidates.json',sorted(results,key=lambda r:r['rank_key']))

def freeze(data,out):
    out=Path(out)
    if (out/'frozen.json').exists(): raise FileExistsError('Already frozen')
    chosen=read_json(out/'candidates.json')[0]
    evidence={str(p.relative_to(out)):sha(p) for p in out.rglob('*.json')}
    f={'data':data.fingerprint,'code_sha256':code_hash(),'selected':chosen,'members':chosen['members'],
       'evidence_hashes':evidence,'timestamp':time.time(),'selection_uses_repeated_audit':False,
       'audit_already_exposed':True,'reference_manifest_sha256':sha(REFERENCE/'manifest.json'),
       'previous_frozen_sha256':sha(PREVIOUS/'runs/main/frozen.json'),
       'previous_audit_sha256':sha(PREVIOUS/'runs/main/audit.json')}
    write_json(out/'frozen.json',f)
    return f

def verify(data,out):
    out=Path(out); f=read_json(out/'frozen.json')
    if f['data']!=data.fingerprint or f['code_sha256']!=code_hash(): raise ValueError('Frozen source or data changed')
    for p,h in f['evidence_hashes'].items():
        if sha(out/p)!=h: raise ValueError('Evidence changed: '+p)
    if f['reference_manifest_sha256']!=sha(REFERENCE/'manifest.json'): raise ValueError('Reference changed')
    if f['previous_frozen_sha256']!=sha(PREVIOUS/'runs/main/frozen.json') or f['previous_audit_sha256']!=sha(PREVIOUS/'runs/main/audit.json'): raise ValueError('Previous frozen evidence changed')
    return f

def final(data,out,device):
    out=Path(out); f=verify(data,out)
    if any(m['backend']!='v3' for m in f['members']):
        write_json(out/'retained_previous.json',{'reason':'No development-selected v3 candidate improved the frozen v2 candidate',
                     'candidate':str(PREVIOUS/'runs/main/candidate.csv'),'sha256':sha(PREVIOUS/'runs/main/candidate.csv')})
        return
    with Budget(BUDGET,'final') as budget:
        for origin in [AUDIT,FINAL]:
            marker=out/('repeated_audit.json' if origin==AUDIT else 'candidate_manifest.json')
            if marker.exists(): continue
            predictions=[]; paths=[]
            for i,member in enumerate(f['members']):
                cfg=Config(**member['config']); dest=out/'final_models'/str(origin)/str(i)
                train(data,cfg,origin,dest,device,member['epochs'],budget,fixed=True)
                predictions.append(predict(data,dest/'best.pt',device)); paths.append(str((dest/'best.pt').resolve()))
            p=np.mean(predictions,axis=0); np.save(out/f'prediction_{origin}.npy',p)
            if origin==AUDIT:
                score=metrics(data.values[origin:origin+289],p); ref=reference(data,origin)
                old=read_json(PREVIOUS/'runs/main/audit.json')['scores']
                write_json(marker,{'scores':score,'reference':ref,'previous_lstm':old,
                     'decision':decision(score,ref),'change_vs_previous_percent':{k:100*(score[k]/old[k]-1) for k in METRICS},
                     'repeated_exposed_historical_evaluation':True,'used_for_this_iteration_selection':False})
            else:
                frame=pd.DataFrame(p,columns=data.columns); frame.insert(0,'timestamp',data.timestamps[origin:origin+289])
                frame.to_csv(out/'candidate.csv',index=False)
                check=pd.read_csv(out/'candidate.csv')
                assert check.shape==(289,218) and check.columns.tolist()==['timestamp',*data.columns]
                assert np.isfinite(check[data.columns].to_numpy()).all() and (check[data.columns]>=0).all().all()
                write_json(marker,{'sha256':sha(out/'candidate.csv'),'frozen_sha256':sha(out/'frozen.json'),
                                  'members':paths,'submitted':False})
        benchmark(data,out,device)

def benchmark(data,out,device):
    out=Path(out); paths=read_json(out/'candidate_manifest.json')['members']
    if device=='cuda': torch.cuda.reset_peak_memory_stats()
    sync(device); start=time.perf_counter()
    entries=[load(path,data,device) for path in paths]
    def run():
        predictions=[]
        for model,saved in entries:
            bank=Bank(data,FINAL,Config(**saved['config']),device,saved['scaler'],True)
            predictions.append(infer(model,bank))
        return np.mean(predictions,axis=0)
    p=run(); sync(device); cold=time.perf_counter()-start
    np.testing.assert_allclose(p,np.load(out/f'prediction_{FINAL}.npy'),rtol=1e-5,atol=1)
    for _ in range(3): run()
    elapsed=[]
    for _ in range(20):
        sync(device); start=time.perf_counter(); run(); sync(device); elapsed.append(time.perf_counter()-start)
    write_json(out/'benchmark.json',{'cold_model_features_first_seconds':cold,'cold_excludes_python_and_cuda_context_startup':True,
       'median_seconds':float(np.median(elapsed)),'p95_seconds':float(np.percentile(elapsed,95)),'samples_seconds':elapsed,
       'parameters':sum(sum(p.numel() for p in model.parameters()) for model,_ in entries),
       'weights_bytes':sum(Path(p).stat().st_size for p in paths),'peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else None,
       'scope':'full 217x289 task, includes features, transfers and ensemble mean'})
