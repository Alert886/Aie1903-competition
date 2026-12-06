"""Independent five-metric review, with paired block resampling as descriptive evidence only."""
from pathlib import Path
import argparse,sys,json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'fusion_next'
sys.path.insert(0,str(PREV))
from support import Data,DEV,CONFIRM,METRICS,current,metrics,write_json,sha
ORIGINS=sorted(DEV+CONFIRM)


def stats(y,p):
    e=np.abs(p-y)
    columns=[e.mean(1),(e*e).mean(1),(e/y).mean(1)*100]
    for t in [3e5,1e6]:
        m=y>=t;columns.extend([(e/y*m).sum(1)*100,m.sum(1)])
    return np.stack(columns,-1)


def weighted(s,w):
    v=w@s;n=w.sum(1)
    return np.column_stack([v[:,0]/n,np.sqrt(v[:,1]/n),v[:,2]/n,v[:,3]/v[:,4],v[:,5]/v[:,6]])


def audit(predictions,name,bootstrap=True):
    data=Data();rows=[];summaries={};out=HERE/'runs'/name;out.mkdir(parents=True,exist_ok=True)
    for origin in ORIGINS:
        p=predictions[origin]
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
    bases={'original':{o:current(o) for o in ORIGINS},
           'previous_tradeoff':{o:np.load(PREV/f'runs/tradeoff/seed42/{o}.npy') for o in ORIGINS}}
    for label,reference in bases.items():
        ratios=[]
        for o in ORIGINS:
            y=data.values[o:o+289];m=metrics(y,predictions[o]);ref=metrics(y,reference[o]);r=np.array([m[k]/ref[k] for k in METRICS]);ratios.append(r)
            rows.append({'reference':label,'origin':o,'start':str(data.timestamps[o]),
                **{k:100*(1-r[j]) for j,k in enumerate(METRICS)},
                'mean_gain_percent':100*(1-r.mean()),'wins':int((r<1).sum())})
        ratios=np.array(ratios)
        summaries[label]={'mean_gain_percent':float(100*(1-ratios.mean())),
            'metric_gain_percent':dict(zip(METRICS,(100*(1-ratios.mean(0))).tolist())),
            'minimum_gain_percent':float(100*(1-ratios.max())),
            'five_each':bool((ratios<1).all()),'five_each_with_numerical_margin_1e_6':bool((ratios<1-1e-6).all()),
            'four_each':bool(((ratios<1).sum(1)>=4).all() and ratios.max()<=1.02 and ratios.mean()<1),
            'mean_improves_each':bool((ratios.mean(1)<1).all())}
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    if bootstrap:
        lo=min(ORIGINS);hi=max(ORIGINS)+289;n=hi-lo;rng=np.random.default_rng(2026);block=36;attempts=1000
        starts=rng.integers(0,n,size=(attempts,int(np.ceil(n/block))))
        ix=(starts[:,:,None]+np.arange(block))%n
        weights=np.stack([np.bincount(v.flatten()[:n],minlength=n) for v in ix])
        candidate={o:stats(data.values[o:o+289],predictions[o]) for o in ORIGINS};valid=np.ones(attempts,bool)
        for o in ORIGINS:
            w=weights[:,o-lo:o-lo+289];s=candidate[o]
            valid&=(w.sum(1)>0)&(w@s[:,4]>0)&(w@s[:,6]>0)
        weights=weights[valid]
        for label,ref in bases.items():
            draws=[]
            for o in ORIGINS:
                w=weights[:,o-lo:o-lo+289]
                draws.append(weighted(candidate[o],w)/weighted(stats(data.values[o:o+289],ref[o]),w))
            gain=100*(1-np.stack(draws,axis=1).mean(1))
            summaries[label]['descriptive_shared_time_block_percentiles']={
                'block_steps':block,'valid_resamples':len(weights),'mean_95_percentiles':np.percentile(gain.mean(1),[2.5,97.5]).tolist(),
                'metric_95_percentiles':{k:np.percentile(gain[:,j],[2.5,97.5]).tolist() for j,k in enumerate(METRICS)}}
    cells=[];segments=[]
    for o in ORIGINS:
        y=data.values[o:o+289];base=bases['original'][o];p=predictions[o]
        for label,s in [('early',slice(0,96)),('middle',slice(96,192)),('late',slice(192,289))]:
            m=metrics(y[s],p[s]);r=metrics(y[s],base[s]);segments.append({'origin':o,'segment':label,**{k:100*(1-m[k]/r[k]) for k in METRICS}})
        e=np.abs(p-y);r=np.abs(base-y)
        for c in range(217):cells.append({'origin':o,'cell':data.columns[c],
            'MAE':100*(1-e[:,c].mean()/r[:,c].mean()),
            'RMSE':100*(1-np.sqrt(np.mean(e[:,c]**2)/np.mean(r[:,c]**2))),
            'MAPE':100*(1-np.mean(e[:,c]/y[:,c])/np.mean(r[:,c]/y[:,c]))})
    pd.DataFrame(cells).to_csv(out/'per_cell.csv',index=False);pd.DataFrame(segments).to_csv(out/'segments.csv',index=False)
    result={'name':name,'references':summaries,'folds':rows,
        'bootstrap_limit':'Descriptive paired absolute-time block resampling preserves overlap, but does not correct repeated historical exposure or candidate selection. Not a blind-test confidence statement.',
        'source_sha256':sha(__file__),'data':data.fingerprint}
    write_json(out/'audit.json',result);print('AUDIT',name,{k:(v['mean_gain_percent'],v['five_each'],v['four_each']) for k,v in summaries.items()},flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);parser.add_argument('--template',required=True)
    a=parser.parse_args();assert '{origin}' in a.template and all(c.isalnum() or c in '_-.' for c in a.name)
    predictions={o:np.load(a.template.format(origin=o),allow_pickle=False) for o in ORIGINS}
    audit(predictions,a.name)
