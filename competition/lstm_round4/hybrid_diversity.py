"""Development-only complementarity screening; never opens audit labels or audit LSTM predictions."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from research.common import ROOT,BASE,PREVIOUS,DEV,METRICS,Data,read_json,write_json,sha,metrics,decision

def mix(f,l,w,mode):
    if w==0:return f.copy()
    if w==1:return l.copy()
    return (1-w)*f+w*l if mode=='arithmetic' else np.expm1((1-w)*np.log1p(f)+w*np.log1p(l))

def main():
    data=Data(); plan=read_json(ROOT/'hybrid_diversity_plan.json'); out=ROOT/'runs/hybrid_diversity';out.mkdir(exist_ok=True)
    if (out/'screening.json').exists():raise FileExistsError('Screen is immutable')
    refdir=BASE/'runs/main/reference'; manifest=read_json(refdir/'manifest.json');inputs={}
    assert manifest['data']==data.fingerprint
    foundation={}
    for o in DEV:
        p=refdir/f'fusion_{o}.npy';assert sha(p)==manifest['files'][p.name];inputs[str(p)]=sha(p);foundation[o]=np.load(p)
    previous=read_json(PREVIOUS/'runs/main/frozen.json');old={}
    for o in DEV:
        predictions=[]
        for m in previous['members']:
            cfg=m['config']; key=cfg['name']+'_'+hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:10]
            paths=list((PREVIOUS/'runs').glob(f'*/search/{key}/{o}/prediction.npy'))+list((PREVIOUS/'runs').glob(f'*/replicas/{key}/{o}/prediction.npy'))
            assert len(paths)==1;inputs[str(paths[0])]=sha(paths[0]);predictions.append(np.load(paths[0]))
        old[o]=np.mean(predictions,axis=0)
        actual=metrics(data.values[o:o+289],old[o]); expected=next(f['scores'] for f in previous['selected']['folds'] if f['origin']==o)
        np.testing.assert_allclose([actual[k] for k in METRICS],[expected[k] for k in METRICS],rtol=1e-12,atol=1e-8)
    sources={'previous_v3_six_seed_mean':old}; configs={}
    records=read_json(ROOT/'runs/phase2/extended.json')
    for name in ['long_log_mse','long_sqrt_pinball','long_asinh_pinball']:
        row=next(r for r in records if r['config']['name']==name)
        sources[name+'_seed42']={}; configs[name+'_seed42']=row['config']
        for f in row['folds']:
            p=ROOT/'runs/phase2/search'/row['id']/str(f['origin'])/'prediction.npy'
            inputs[str(p)]=sha(p);sources[name+'_seed42'][f['origin']]=np.load(p)
            actual=metrics(data.values[f['origin']:f['origin']+289],sources[name+'_seed42'][f['origin']])
            np.testing.assert_allclose([actual[k] for k in METRICS],[f['scores'][k] for k in METRICS],rtol=1e-12,atol=1e-8)
    write_json(out/'registered.json',{'plan_sha256':sha(ROOT/'hybrid_diversity_plan.json'),'code_sha256':sha(__file__),
                    'inputs':inputs,'data':data.fingerprint,'configs':configs})
    rows=[]
    for name,lstm in sources.items():
        for mode in plan['modes']:
            for w in plan['lstm_weights']:
                if mode!='arithmetic' and w in [0,1]:continue
                folds=[]
                for o in DEV:
                    ref=metrics(data.values[o:o+289],foundation[o]);score=metrics(data.values[o:o+289],mix(foundation[o],lstm[o],w,mode))
                    folds.append({'origin':o,'score':score,'decision':decision(score,ref),'ratios':{k:score[k]/ref[k] for k in METRICS}})
                ratios={k:float(np.mean([f['ratios'][k] for f in folds])) for k in METRICS}
                mean=float(np.mean(list(ratios.values())));worst=max(f['decision']['worst_ratio'] for f in folds)
                rows.append({'source':name,'mode':mode,'lstm_weight':w,'relative_mean':mean,'mean_metric_wins':sum(v<1 for v in ratios.values()),
                             'strict_pass':all(f['decision']['passes'] for f in folds),'worst_fold_metric_ratio':worst,
                             'mean_gate_pass':bool(mean<1 and sum(v<1 for v in ratios.values())>=3 and worst<=1.02),'folds':folds})
    rows=sorted(rows,key=lambda r:(not r['strict_pass'],r['relative_mean'],r['worst_fold_metric_ratio'],r['lstm_weight']))
    write_json(out/'screening.json',rows)
    pd.DataFrame([{k:v for k,v in r.items() if k!='folds'} for r in rows]).to_csv(out/'screening.csv',index=False)
    qualified=[]
    for r in rows:
        if r['strict_pass'] and r['source'] not in qualified: qualified.append(r['source'])
    write_json(out/'next_step.json',{'strict_qualifying_sources':qualified,'new_configs_to_repeat':[configs[n] for n in qualified if n in configs][:2],
       'repeated_history_not_scored':True,'current_v3_hybrid_remains_experimental':True})
    print('HYBRID_DIVERSITY_DEVELOPMENT_COMPLETE',qualified,flush=True)
    print(json.dumps([{k:v for k,v in r.items() if k!='folds'} for r in rows[:8]],ensure_ascii=False,indent=2))
if __name__=='__main__':main()
