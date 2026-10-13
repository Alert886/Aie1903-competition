"""Evaluation only. Reference predictions never enter pure_lstm training or input."""
import argparse, dataclasses, hashlib, sys, time
from pathlib import Path
import numpy as np
from pure_lstm import ROOT, Data, metrics, sha, write_json, read_json, configurations, source_hash

KEYS=['MAE','RMSE','MAPE','M3','M6'];DEV=[720,864,1008];CONF=[576,1152,1439]

def baseline(origin,ensemble=False):
    seeds=[42,1903,2026] if ensemble else [42]
    return np.mean([np.load(ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{origin}/prediction0300.npy') for s in seeds],axis=0)

def assess(predictions,origins):
    data=Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];s=metrics(y,predictions[o]);ref=metrics(y,baseline(o));r=np.array([s[k]/ref[k] for k in KEYS])
        fusion=metrics(y,np.load(ROOT.parent/f'fusion_frontier/runs/final_models/{o}/candidate.npy'))
        old_ensemble=metrics(y,baseline(o,True))
        rows.append({'origin':o,'scores':s,'pure_reference':ref,'ratios':dict(zip(KEYS,r.tolist())),
          'pure_ensemble_reference':old_ensemble,'fusion_reference':fusion,'mean_ratio':float(r.mean()),'worst_ratio':float(r.max()),'wins':int((r<1).sum()),
          'ratio_to_fusion':{k:s[k]/fusion[k] for k in KEYS}})
    return {'folds':rows,'all_five':all(x['wins']==5 for x in rows),'all_four':all(x['wins']>=4 for x in rows),
        'mean_ratio':float(np.mean([r['mean_ratio'] for r in rows])),'worst_ratio':max(r['worst_ratio'] for r in rows),
        'fusion_mean_ratio':float(np.mean([list(r['ratio_to_fusion'].values()) for r in rows]))}

def rank(row):return (not row['all_five'],row['worst_ratio'],row['mean_ratio'])

def screen():
    rows=[]
    plan=[(ci,cfg,[300,600,1200]) for ci,cfg in enumerate(configurations())]
    extra=ROOT/'runs/short_steps_registration.json'
    if extra.exists():
        from pure_lstm import Config
        plan += [(r['config_index'],Config(**r['config']),[75,150,225]) for r in read_json(extra)['selected']]
    for ci,cfg,steps in plan:
        for step in steps:
            files={o:ROOT/f'runs/models/{cfg.name}/seed42/{o}/prediction{step:04}.npy' for o in DEV}
            if not all(f.exists() for f in files.values()):continue
            row=assess({o:np.load(f) for o,f in files.items()},DEV)
            row.update(config=dataclasses.asdict(cfg),config_index=ci,steps=step,name=f'{cfg.name}@{step}',prediction_sha256={str(o):sha(f) for o,f in files.items()})
            rows.append(row)
    rows.sort(key=rank);write_json(ROOT/'runs/screening.json',rows)
    for r in rows[:10]:print(r['name'],'wins',[x['wins'] for x in r['folds']],'gain',100*(1-r['mean_ratio']),'worst',r['worst_ratio'],'fusion_worse',100*(r['fusion_mean_ratio']-1))
    return rows

def freeze():
    path=ROOT/'runs/frozen.json';assert not path.exists(),'Frozen selection cannot be overwritten'
    rows=screen();expected=48 if (ROOT/'runs/short_steps_registration.json').exists() else 36
    assert len(rows)==expected,'All registered configurations/checkpoints required'
    selected=[]
    for row in rows:
        if row['config_index'] not in [r['config_index'] for r in selected]:selected.append(row)
        if len(selected)==2:break
    write_json(path,{'selected':selected,'repeat':selected[0]['name'],'source':source_hash(),'evaluation_source':sha(__file__),
         'created_epoch':time.time(),'selection_origins':DEV,'confirmation_origins':CONF,'all_history_exposed':True,'protocol_sha256':sha(ROOT/'protocol.json'),
         'short_registration_sha256':sha(ROOT/'runs/short_steps_registration.json') if expected==48 else None})

def frozen():
    f=read_json(ROOT/'runs/frozen.json');assert f['source']==source_hash() and f['evaluation_source']==sha(__file__)
    if f.get('short_registration_sha256'):assert f['short_registration_sha256']==sha(ROOT/'runs/short_steps_registration.json')
    return f

def confirm():
    path=ROOT/'runs/confirmation.json';assert not path.exists()
    out=[]
    for row in frozen()['selected']:
        preds={o:np.load(ROOT/f"runs/models/{row['config']['name']}/seed42/{o}/prediction{row['steps']:04}.npy") for o in CONF}
        out.append({'name':row['name'],**assess(preds,CONF)})
    write_json(path,out);print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','freeze','confirm']);a=p.parse_args()
    globals()[a.mode]()
