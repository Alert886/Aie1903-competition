"""Fixed bridge seeds, source identities, all metrics and unavailable-data disclosure."""
import csv,time
import numpy as np
import bridge_confirm as c
b=c.b;ROOT=c.ROOT;known=c.known


def main():
    out=ROOT/'runs/seed_sensitivity.json';assert not out.exists()
    frozen=b.read(ROOT/'runs/frozen.json');manifest=b.read(ROOT/'confirmation_inputs.json');conf=b.read(ROOT/'runs/confirmation.json')
    assert conf['frozen_sha256']==b.sha(ROOT/'runs/frozen.json')
    rows=[];table=[];missing=[]
    for recipe in frozen['selected']:
        allpred={}
        for seed in [42,1903,2026]:
            available=manifest['models'][recipe['pure_candidate']][str(seed)]
            if not all(str(o) in available for o in b.ALL):
                missing.append({'name':recipe['name'],'seed':seed,'reason':'Upstream model was not trained for all required origins; no new training requested by this audit.'});continue
            ps={o:c.predict(recipe,o,seed) for o in b.ALL+([1728] if '1728' in available else [])};allpred[seed]=ps
            for o,p in ps.items():
                path=ROOT/f'runs/seed_predictions/{recipe["name"]}/{seed}/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
            r=known.report(ps,b.ALL)
            if seed==42:assert r==next(x['all_six'] for x in conf['results'] if x['name']==recipe['name'])
            rows.append({'name':recipe['name'],'seed':seed,**r,'versus_mean_options':c.mean_comparison(ps)})
        if len(allpred)==3:
            origins=set.intersection(*(set(p) for p in allpred.values()));avg={o:np.mean([allpred[s][o] for s in [42,1903,2026]],axis=0) for o in sorted(origins)}
            for o,p in avg.items():
                path=ROOT/f'runs/seed_predictions/{recipe["name"]}/equal_average/{o}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
            rows.append({'name':recipe['name'],'seed':'equal_average_diagnostic_only',**known.report(avg,b.ALL),'versus_mean_options':c.mean_comparison(avg)})
    data=b.Data()
    for r in rows:
        for ref in ['current','strong']:r[ref]['improved_mean_metrics']=sum(g>0 for g in r[ref]['metric_gain_percent'].values())
        for fold in r['folds']:
            for ref in ['current','strong']:
                item={'name':r['name'],'seed':r['seed'],'origin':fold['origin'],'timestamp':str(data.timestamps[fold['origin']]),'reference':ref,
                      'mean_gain_percent':fold[ref]['mean_gain_percent'],'improved_metrics':fold[ref]['improved_metrics']}
                item.update(dict(zip(b.METRICS,100*(1-np.array(fold[ref]['ratios'])))));table.append(item)
        print('AUDIT',r['name'],r['seed'],'current gain',r['current']['mean_gain_percent'],'mean wins',r['current']['improved_mean_metrics'],
              'improved origins',r['current']['improved_origins'],flush=True)
    with (ROOT/'runs/metric_gains.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    b.write(out,{'results':rows,'missing':missing,'created_unix':time.time(),'source_sha256':b.sha(__file__),
        'policy':'Frozen bridge coefficients, upstream pure-model architecture and checkpoint remain unchanged. Only pure-model seed changes; current quantile15 anchor stays fixed. No seed selection or fitting.',
        'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'input_manifest_sha256':b.sha(ROOT/'confirmation_inputs.json'),'training_runs':0,'gpu_hours':0})


if __name__=='__main__':main()
