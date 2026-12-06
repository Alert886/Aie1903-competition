"""Fixed DEV recipes, seed averages and pre-registered matched log controls."""
import argparse,dataclasses,importlib.metadata,platform
import numpy as np
import pandas as pd
import torch
from shapelevel import *
from evaluate_shape import DEV,CONF,KEYS,frozen,assess,prediction_path
ORIGINS=DEV+CONF+[1728]

def train_fixed(row,origins,seeds):
    for seed in seeds:
        cfg=Config(**row['config']);cfg.seed=seed
        for o in origins:
            p=prediction_path(row,o,seed)
            if p.exists():
                identity=read_json(p.parent/'complete.json')['identity']
                assert identity['source']==source_hash() and identity['data']==Data().fingerprint and identity['config']==dataclasses.asdict(cfg)
                assert row['steps'] in identity['steps'];continue
            train(cfg,o,(row['steps'],))

def export(preds,out):
    data=Data();out.mkdir(parents=True,exist_ok=True)
    for o,p in preds.items():
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all();np.save(out/f'{o}.npy',p)
    f=pd.DataFrame(preds[1728],columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:].astype(str));f.to_csv(out/'candidate.csv',index=False)

def dev_seeds():
    records=[]
    for row in frozen()['selected']:
        train_fixed(row,DEV,[42,1903,2026]);family=[]
        for seed in [42,1903,2026]:
            pred={o:np.load(prediction_path(row,o,seed)) for o in DEV};family.append(pred)
            folder=ROOT/f'runs/final/{row["id"]}/{seed}';folder.mkdir(parents=True,exist_ok=True)
            for o,p in pred.items():np.save(folder/f'{o}.npy',p)
        folder=ROOT/f'runs/final/{row["id"]}/equal_average';folder.mkdir(parents=True,exist_ok=True)
        for o in DEV:np.save(folder/f'{o}.npy',np.mean([p[o] for p in family],0))
        records.append({'id':row['id'],'recipe':row['name'],'selection_changed':False,'paths':{str(o):str((folder/f'{o}.npy').relative_to(ROOT)).replace('\\','/') for o in DEV},'sha256':{str(o):sha(folder/f'{o}.npy') for o in DEV}})
    write_json(ROOT/'runs/dev_seed_metadata.json',records);print('Fixed-structure three-seed DEV means ready; no CONF computed.',flush=True)

def seed42():
    for row in frozen()['selected']:
        train_fixed(row,CONF+[1728],[42]);p={o:np.load(prediction_path(row,o)) for o in ORIGINS}
        for o in DEV:np.testing.assert_array_equal(p[o],np.load(ROOT/row['development_paths'][str(o)]))
        export(p,ROOT/f'runs/final/{row["id"]}/42')
    print('Seed42 ALL7 exported. No CONF numbers displayed.',flush=True)

def stability():
    rows=[]
    for row in frozen()['selected']:
        train_fixed(row,ORIGINS,[42,1903,2026]);members=[]
        for seed in [42,1903,2026]:
            p={o:np.load(prediction_path(row,o,seed)) for o in ORIGINS};members.append(p);export(p,ROOT/f'runs/final/{row["id"]}/{seed}')
            rows.append({'id':row['id'],'name':row['name'],'seed':seed,**assess(p,DEV+CONF)})
        mean={o:np.mean([p[o] for p in members],0) for o in ORIGINS};export(mean,ROOT/f'runs/final/{row["id"]}/equal_average')
        rows.append({'id':row['id'],'name':row['name'],'seed':'equal_average',**assess(mean,DEV+CONF)})
    write_json(ROOT/'runs/stability.json',rows);print('Fixed three-seed stability completed; scores sealed until root freeze.',flush=True)

def control_row(row):
    r=dict(row);cfg=dict(row['config']);cfg['expert']='log';cfg['name']=f'{cfg["anchor"]}_log_s{cfg["smoothing"]}'
    return {**r,'config':cfg,'name':f'{cfg["name"]}@{row["steps"]}'}

def controls():
    result=[]
    for row in frozen()['selected']:
        control=control_row(row);train_fixed(control,ORIGINS,[42,1903,2026]);family=[]
        for seed in [42,1903,2026]:
            p={o:np.load(prediction_path(control,o,seed)) for o in ORIGINS};family.append(p);export(p,ROOT/f'runs/matched_control/{row["id"]}/{seed}')
        family.append({o:np.mean([p[o] for p in family],0) for o in ORIGINS})
        export(family[-1],ROOT/f'runs/matched_control/{row["id"]}/equal_average')
        for seed,p in zip([42,1903,2026,'equal_average'],family):
            folds=[]
            for o in DEV+CONF:
                y=Data().values[o:o+289];new=metrics(y,np.load(ROOT/f'runs/final/{row["id"]}/{seed}/{o}.npy'));old=metrics(y,p[o])
                folds.append({'origin':o,'new_scores':new,'control_scores':old,'ratios':{k:new[k]/old[k] for k in KEYS}})
            matrix=np.array([list(f['ratios'].values()) for f in folds]);result.append({'id':row['id'],'seed':seed,'control':control['name'],'same_recipe':row['config']['expert']=='log',
                'mean_ratio':float(matrix.mean()),'metric_mean_ratios':dict(zip(KEYS,matrix.mean(0).tolist())),'improved_folds':int((matrix.mean(1)<1).sum()),'folds':folds})
    write_json(ROOT/'runs/matched_controls.json',result);print('Matched log-only controls complete; no reselection.',flush=True)

def verify():
    checks=[];seen=set();runtime()
    with Ledger():
        for row in frozen()['selected']+[control_row(r) for r in frozen()['selected']]:
            for seed in [42,1903,2026]:
                for o in ORIGINS:
                    path=prediction_path(row,o,seed).with_name(f'step{row["steps"]:04}.pt')
                    if str(path) in seen:continue
                    seen.add(str(path));m,b=load(path,o);p=infer(m,b);expected=np.load(prediction_path(row,o,seed));np.testing.assert_allclose(p,expected,rtol=2e-6,atol=.1)
                    changed=Data();changed.values[o:]*=101;np.testing.assert_array_equal(p,infer(m,Bank(changed,o,m.cfg,'cuda',False)))
                    checks.append({'checkpoint':str(path.relative_to(ROOT)).replace('\\','/'),'sha256':sha(path),'max_difference':float(abs(p-expected).max()),'prefix_exact':True})
    write_json(ROOT/'runs/reload.json',{'checks':checks})
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32})
    print('Reloaded and prefix-tested',len(checks),'checkpoints.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dev_seeds','seed42','stability','controls','verify']);a=p.parse_args();globals()[a.mode]()
