"""Reference forecasts are evaluation-only; train/input never imports this module."""
import argparse,dataclasses,time
from functools import lru_cache
import numpy as np
from shapelevel import ROOT,Data,metrics,sha,read_json,write_json,configurations,source_hash
KEYS=['MAE','RMSE','MAPE','M3','M6'];DEV=[720,864,1008];CONF=[576,1152,1439]

@lru_cache(None)
def reference_scores(o):
    data=Data();y=data.values[o:o+289]
    old=[np.load(ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy') for s in [42,1903,2026]]
    split='development' if o in DEV else 'confirmation'
    return {
      'old_three':metrics(y,np.mean(old,0)),
      'old_single':metrics(y,old[0]),
      'current_fusion':metrics(y,np.load(ROOT.parent/f'accuracy_shape_next/runs/joint_final/all_g5_weakest/{o}.npy')),
      'previous_pure':metrics(y,np.load(ROOT.parent/f'lstm_accuracy_next/runs/final/ensemble/equal_average/{o}.npy'))}

def assess(preds,origins):
    data=Data();rows=[]
    for o in origins:
        scores=metrics(data.values[o:o+289],preds[o]);refs=reference_scores(o)
        ratios={name:{k:scores[k]/ref[k] for k in KEYS} for name,ref in refs.items()}
        r=ratios['previous_pure']
        rows.append({'origin':o,'scores':scores,'reference_scores':refs,'ratios':r,'reference_ratios':ratios,
            'mean_ratio':float(np.mean(list(r.values()))),'wins':sum(v<1 for v in r.values())})
    matrix=np.array([list(r['ratios'].values()) for r in rows]);means=matrix.mean(0);folds=matrix.mean(1)
    return {'folds':rows,'metric_mean_ratios':dict(zip(KEYS,means.tolist())),'mean_ratio':float(matrix.mean()),
       'five_mean_improved':bool((means<1).all()),'improved_folds':int((folds<1).sum()),
       'majority_improved':bool((folds<1).sum()>len(origins)//2),'worst_ratio':float(matrix.max()),
       'reference_mean_ratios':{name:float(np.mean([list(r['reference_ratios'][name].values()) for r in rows])) for name in rows[0]['reference_ratios']}}

def rank(r):return (not r['five_mean_improved'],not (r['majority_improved'] and r['mean_ratio']<1),r['mean_ratio'],r['worst_ratio'])

def prediction_path(row,o,seed=42):return ROOT/f'runs/models/{row["config"]["name"]}/seed{seed}/{o}/prediction{row["steps"]:04}.npy'

def screen():
    rows=[]
    for ci,cfg in enumerate(configurations()):
        for steps in [100,250,500,1000]:
            row={'config':dataclasses.asdict(cfg),'config_index':ci,'steps':steps,'name':f'{cfg.name}@{steps}'}
            paths={o:prediction_path(row,o) for o in DEV}
            if not all(p.exists() for p in paths.values()):continue
            row.update(assess({o:np.load(p) for o,p in paths.items()},DEV))
            row['prediction_sha256']={str(o):sha(p) for o,p in paths.items()};rows.append(row)
    rows.sort(key=rank);write_json(ROOT/'runs/screening.json',rows)
    for r in rows[:10]:print(r['name'],'gain',round(100*(1-r['mean_ratio']),6),'five',r['five_mean_improved'],'folds',r['improved_folds'])
    return rows

def freeze():
    target=ROOT/'runs/frozen.json';assert not target.exists()
    rows=screen();assert len(rows)==72,len(rows)
    configs=set();selected=[]
    for r in rows:
        if r['config']['name'] in configs:continue
        configs.add(r['config']['name']);selected.append(r)
        if len(selected)==2:break
    for i,row in enumerate(selected):
        row['id']=f'candidate{i}';folder=ROOT/'runs/frozen_dev'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for o in DEV:np.save(folder/f'{o}.npy',np.load(prediction_path(row,o)))
        row['development_paths']={str(o):str((folder/f'{o}.npy').relative_to(ROOT)).replace('\\','/') for o in DEV}
        row['development_sha256']={str(o):sha(folder/f'{o}.npy') for o in DEV}
    write_json(target,{'selected':selected,'ranked_candidates':selected,'selection_origins':DEV,'confirmation_origins':CONF,
        'source':source_hash(),'evaluation_source':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),'created_epoch':time.time(),'all_history_exposed':True})
    print('FROZEN',[(r['id'],r['name'],r['mean_ratio']) for r in selected],flush=True)

def frozen():
    r=read_json(ROOT/'runs/frozen.json');assert r['source']==source_hash() and r['evaluation_source']==sha(__file__);return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','freeze']);a=p.parse_args();globals()[a.mode]()
