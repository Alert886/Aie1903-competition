"""Reference predictions are read in evaluation only, never training or neural input."""
import argparse,dataclasses,time
import numpy as np
from refine import ROOT,Data,metrics,sha,read_json,write_json,configurations,source_hash
KEYS=['MAE','RMSE','MAPE','M3','M6'];DEV=[720,864,1008];CONF=[576,1152,1439]

def reference(o,ensemble=False):
    return np.mean([np.load(ROOT.parent/f'lstm_robust/runs/steps/log_metric25/seed{s}/{o}/prediction0300.npy') for s in ([42,1903,2026] if ensemble else [42])],axis=0)

def assess(preds,origins):
    data=Data();rows=[]
    for o in origins:
        y=data.values[o:o+289];scores=metrics(y,preds[o]);old=metrics(y,reference(o));old3=metrics(y,reference(o,True))
        strong=metrics(y,np.load(ROOT.parent/f'fusion_frontier/runs/final_models/{o}/candidate.npy'))
        previous=metrics(y,np.load(ROOT.parent/f'lstm_pure_next/runs/final/42/{o}.npy'))
        r={k:scores[k]/old[k] for k in KEYS}
        rows.append({'origin':o,'scores':scores,'old_pure':old,'old_pure_three_seeds':old3,'strong_fusion':strong,'previous_pure':previous,
          'ratios':r,'mean_ratio':float(np.mean(list(r.values()))),'wins':sum(v<1 for v in r.values()),
          'ratio_old_three':{k:scores[k]/old3[k] for k in KEYS},'ratio_strong':{k:scores[k]/strong[k] for k in KEYS},
          'ratio_previous':{k:scores[k]/previous[k] for k in KEYS}})
    ratios=np.array([list(r['ratios'].values()) for r in rows]);mean=ratios.mean(0);folds=ratios.mean(1)
    return {'folds':rows,'metric_mean_ratios':dict(zip(KEYS,mean.tolist())),'mean_ratio':float(ratios.mean()),
      'five_mean_improved':bool((mean<1).all()),'improved_folds':int((folds<1).sum()),'majority_improved':int((folds<1).sum())>len(origins)//2,
      'worst_ratio':float(ratios.max()),'old_three_mean_ratio':float(np.mean([list(r['ratio_old_three'].values()) for r in rows])),
      'strong_mean_ratio':float(np.mean([list(r['ratio_strong'].values()) for r in rows])),
      'previous_mean_ratio':float(np.mean([list(r['ratio_previous'].values()) for r in rows]))}

def rank(r):return (not r['five_mean_improved'],not r['majority_improved'],r['mean_ratio'],r['worst_ratio'])

def screen():
    rows=[]
    for ci,cfg in enumerate(configurations()):
        for steps in [75,150,300,600]:
            paths={o:ROOT/f'runs/models/{cfg.name}/seed42/{o}/prediction{steps:04}.npy' for o in DEV}
            if not all(p.exists() for p in paths.values()):continue
            r=assess({o:np.load(p) for o,p in paths.items()},DEV)
            r.update(config=dataclasses.asdict(cfg),config_index=ci,steps=steps,name=f'{cfg.name}@{steps}',prediction_sha256={str(o):sha(p) for o,p in paths.items()})
            rows.append(r)
    rows.sort(key=rank);write_json(ROOT/'runs/screening.json',rows)
    for r in rows[:10]:print(r['name'],'gain',round(100*(1-r['mean_ratio']),5),'five_means',r['five_mean_improved'],'folds',r['improved_folds'],'strong_gap',round(100*(r['strong_mean_ratio']-1),5))
    return rows

def freeze():
    p=ROOT/'runs/frozen.json';assert not p.exists()
    rows=screen();assert len(rows)==40
    chosen=[]
    for r in rows:
        if r['config_index'] not in [x['config_index'] for x in chosen]:chosen.append(r)
        if len(chosen)==2:break
    write_json(p,{'selected':chosen,'primary':chosen[0]['name'],'selection_origins':DEV,'confirmation_origins':CONF,
       'source':source_hash(),'evaluation_source':sha(__file__),'protocol_sha256':sha(ROOT/'protocol.json'),'created_epoch':time.time(),'all_history_exposed':True})

def frozen():
    r=read_json(ROOT/'runs/frozen.json');assert r['source']==source_hash() and r['evaluation_source']==sha(__file__);return r

def confirm():
    p=ROOT/'runs/confirmation.json';assert not p.exists()
    rows=[]
    for r in frozen()['selected']:
        pred={o:np.load(ROOT/f'runs/models/{r["config"]["name"]}/seed42/{o}/prediction{r["steps"]:04}.npy') for o in CONF}
        rows.append({'name':r['name'],**assess(pred,CONF)})
    write_json(p,rows)
    for r in rows:print('CONFIRM',r['name'],'gain',100*(1-r['mean_ratio']),'five',r['five_mean_improved'],'folds',r['improved_folds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['screen','freeze','confirm']);a=p.parse_args();globals()[a.mode]()
