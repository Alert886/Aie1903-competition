"""Audit frozen outcomes, segment errors and describe paired temporal variability without retuning."""
import csv
from support import *


def sufficient(y,p):
    e=np.abs(p-y)
    cols=[e.mean(1),(e*e).mean(1),(e/y).mean(1)*100]
    for t in [3e5,1e6]:
        m=y>=t;cols.extend([(e/y*m).sum(1)*100,m.sum(1)])
    return np.stack(cols,axis=-1)


def weighted_scores(stats,w):
    den=w.sum(1);s=w@stats
    return np.column_stack([s[:,0]/den,np.sqrt(s[:,1]/den),s[:,2]/den,s[:,3]/s[:,4],s[:,5]/s[:,6]])


def main():
    data=Data();results=read_json(ROOT/'runs/confirmation.json');origins=sorted(DEV+CONFIRM);out=ROOT/'reports';out.mkdir(exist_ok=True)
    summary=[];table=[]
    for row in results:
        predictions={o:np.load(ROOT/('runs/refit' if o in DEV else 'runs/confirmation')/row['name']/f'{o}.npy') for o in origins}
        check=evaluate(predictions,origins)
        ratios=np.array([[f['metrics'][k]/f['reference'][k] for k in METRICS] for f in check['folds']])
        metric_gains=100*(1-ratios.mean(0));gain=float(metric_gains.mean())
        aggregate_pass=bool(gain>0 and (metric_gains>0).sum()>=4 and metric_gains.min()>=-2.)
        for f in check['folds']:
            for k in METRICS:table.append({'candidate':row['name'],'origin':f['origin'],'metric':k,'baseline':f['reference'][k],
                'candidate_error':f['metrics'][k],'relative_gain_percent':100*(1-f['metrics'][k]/f['reference'][k]),'strict_fold_pass':f['passes']})
        paired={o:(sufficient(data.values[o:o+289],current(o)),sufficient(data.values[o:o+289],predictions[o])) for o in origins}
        bands=[]
        for block in [12,36,72]:
            rng=np.random.default_rng(2026);low=min(origins);high=max(origins)+289;count=high-low
            samples=rng.integers(0,count,size=(1000,int(np.ceil(count/block))))
            indexes=(samples[:,:,None]+np.arange(block))%count
            weights=np.stack([np.bincount(v.flatten()[:count],minlength=count) for v in indexes])
            valid=np.ones(len(weights),dtype=bool)
            for o in origins:
                w=weights[:,o-low:o-low+289];stats=paired[o][0]
                valid&=(w.sum(1)>0)&(w@stats[:,4]>0)&(w@stats[:,6]>0)
            weights=weights[valid]
            arrays=[]
            for o in origins:
                w=weights[:,o-low:o-low+289];old,new=paired[o];arrays.append(weighted_scores(new,w)/weighted_scores(old,w))
            g=100*(1-np.stack(arrays,axis=1).mean((1,2)));bands.append({'block_steps':block,'attempted_replicates':1000,'valid_replicates':int(valid.sum()),'discarded_empty_fold_replicates':int((~valid).sum()),'gain_95_percentiles':np.percentile(g,[2.5,97.5]).tolist()})
        segments=[]
        for o in origins:
            y=data.values[o:o+289];p=predictions[o];base=current(o)
            for name,idx in [('first',slice(0,96)),('middle',slice(96,192)),('last',slice(192,289))]:
                m=metrics(y[idx],p[idx]);r=metrics(y[idx],base[idx]);segments.append({'origin':o,'segment':name,'metric_gains':{k:100*(1-m[k]/r[k]) for k in METRICS}})
        summary.append({'name':row['name'],'six_fold_gain_percent':gain,'metric_gains_percent':dict(zip(METRICS,metric_gains.tolist())),
            'strict_every_fold_pass':check['strict_pass'],'aggregate_four_metric_pass':aggregate_pass,'folds':check['folds'],
            'descriptive_bootstrap':bands,'bootstrap_limit':'Shared absolute-time block weights preserve overlap dependence; descriptive only, not adjusted for repeated model selection or already-exposed historical labels.',
            'segments':segments})
    write_json(ROOT/'runs/audited_summary.json',summary)
    with (out/'metrics.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print('AUDITED',[(r['name'],r['six_fold_gain_percent'],r['aggregate_four_metric_pass'],r['strict_every_fold_pass']) for r in summary],flush=True)


if __name__=='__main__':main()
