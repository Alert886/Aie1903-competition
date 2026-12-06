"""Fixed-recipe seed sensitivity, complete metric tables and non-submitted CSV exports."""
import csv, time
import numpy as np
import pandas as pd
import mean_run as run
b=run.b;ROOT=run.ROOT


def main():
    target=ROOT/'runs/seed_sensitivity.json';assert not target.exists()
    frozen=b.read(ROOT/'runs/frozen.json');conf=b.read(ROOT/'runs/confirmation.json')
    assert frozen['source_sha256']==b.sha(ROOT/'mean_run.py') and conf['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    rows=[];table=[];checks=[];exports=[];data=b.Data()
    for recipe in frozen['selected']:
        all_predictions={}
        for seed in [42,1903,2026]:
            predictions={}
            for o in b.ALL+[1728]:
                p=run.predict(recipe,o,seed);predictions[o]=p
                assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
                path=ROOT/f'runs/seed_predictions/{recipe["name"]}/{seed}/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
                if seed==42:
                    old=ROOT/f'runs/{"development" if o in b.DEV else "confirmation"}/{recipe["name"]}/{o}.npy' if o!=1728 else ROOT/f'runs/final_predictions/{recipe["name"]}.npy'
                    delta=float(np.abs(p-np.load(old)).max());assert delta==0;checks.append({'name':recipe['name'],'origin':o,'maximum_reload_difference':delta})
            result=run.report(predictions,b.ALL)
            if seed==42:assert result==next(r['all_six'] for r in conf['results'] if r['name']==recipe['name'])
            rows.append({'name':recipe['name'],'seed':seed,**result});all_predictions[seed]=predictions
        avg={o:np.mean([all_predictions[s][o] for s in [42,1903,2026]],axis=0) for o in b.ALL+[1728]}
        for o,p in avg.items():
            path=ROOT/f'runs/seed_predictions/{recipe["name"]}/equal_average/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
        rows.append({'name':recipe['name'],'seed':'equal_average_diagnostic_only',**run.report(avg,b.ALL)})
        pred=all_predictions[42][1728];frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:])
        out=ROOT/f'runs/csv/{recipe["name"]}.csv';out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists();frame.to_csv(out,index=False)
        loaded=pd.read_csv(out,parse_dates=['timestamp']);assert loaded.shape==(289,218) and loaded.columns.tolist()==['timestamp',*data.columns]
        assert pd.DatetimeIndex(loaded.timestamp).equals(data.timestamps[1728:]);np.testing.assert_allclose(loaded[data.columns].to_numpy(),pred,rtol=1e-14,atol=1e-8)
        exports.append({'name':recipe['name'],'path':str(out.relative_to(ROOT)),'sha256':b.sha(out),'status':'Trade-off research candidate; not a comprehensive upgrade over current quantile15, not submitted.'})
    for r in rows:
        for ref in ['current','strong']:r[ref]['mean_improved_metric_count']=sum(g>0 for g in r[ref]['metric_gain_percent'].values())
        for fold in r['folds']:
            for ref in ['current','strong']:
                record={'name':r['name'],'seed':r['seed'],'origin':fold['origin'],'timestamp':str(data.timestamps[fold['origin']]),'reference':ref,
                        'improved_metric_count':fold[ref]['improved_metrics'],'mean_gain_percent':fold[ref]['mean_gain_percent']}
                record.update(dict(zip(b.METRICS,100*(1-np.array(fold[ref]['ratios'])))));table.append(record)
        print('AUDIT',r['name'],r['seed'],'current gain',round(r['current']['mean_gain_percent'],6),
              'current mean wins',r['current']['mean_improved_metric_count'],'origins',r['current']['improved_origins'],flush=True)
    with (ROOT/'runs/metric_gains.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    b.write(target,{'results':rows,'source_sha256':b.sha(__file__),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'created_unix':time.time(),
        'audit_policy':'All cycle forecasts including the upgraded current-base prediction use the same alternate seed. References remain fixed seed42 current and strong baseline. No refitting or seed selection.',
        'current_base_seed_files':'Previously generated immutable quantile15_sensitivity arrays. All input hashes registered before this search.',
        'seed42_reload_checks':checks,'seed42_metric_recalculation_identical':True,'exports':exports,'gpu_hours':0,'training_runs':0})


if __name__=='__main__':main()
