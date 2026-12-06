"""Audit fixed forecasts, with formulas independent of the fitting gradients."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import shape as s
b=s.b;ROOT=s.ROOT;PARENT=s.PARENT

def metrics_independent(y,p):
    e=np.abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),100*np.mean(e/y),100*np.mean(e[y>=3e5]/y[y>=3e5]),100*np.mean(e[y>=1e6]/y[y>=1e6])])

def evaluate(paths):
    data=b.Data();rows=[]
    for o in b.ALL:
        p=paths[str(o)];file=PARENT/p['path'];assert b.sha(file)==p['sha256']
        a=np.load(file,allow_pickle=False);y=data.values[o:o+289]
        assert a.shape==y.shape==(289,217) and np.isfinite(a).all() and (a>=0).all()
        m=metrics_independent(y,a);np.testing.assert_allclose(m,[b.metrics(y,a)[k] for k in b.METRICS],rtol=1e-12)
        rows.append({'origin':o,'timestamp':str(data.timestamps[o]),'prediction_sha256':b.sha(file),'metrics':dict(zip(b.METRICS,m.tolist())),
            'current_ratios':(m/metrics_independent(y,s.current(o))).tolist(),
            'q15_ratios':(m/metrics_independent(y,s.old.load(o)['current'])).tolist()})
    out={'folds':rows}
    for key in ['current','q15']:
        r=np.array([x[key+'_ratios'] for x in rows]);out[key]={'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gain_percent':dict(zip(b.METRICS,(100*(1-r.mean(0))).tolist())),
            'improved_origins':int((r.mean(1)<1).sum()),'mean_metric_wins':int((r.mean(0)<1-1e-8).sum()),
            'worst_single_deterioration_percent':float(max(0,100*(r.max()-1))),
            'worst_fold_mean_gain_percent':float(100*(1-r.mean(1).max()))}
    c=out['current'];out['eligible']=bool(c['mean_gain_percent']>1e-6 and c['improved_origins']>=4 and c['worst_single_deterioration_percent']<=2)
    out['preferred_five']=out['eligible'] and c['mean_metric_wins']==5
    out['fallback_four']=out['eligible'] and c['mean_metric_wins']>=4
    return out

def main(manifest):
    entries=b.read(manifest)['candidates'];rows=[];flat=[];data=b.Data()
    for item in entries:
        report=evaluate(item['predictions']);report['name']=item['name'];report['route']=item['route']
        if 'csv' in item:
            p=PARENT/item['csv'];df=pd.read_csv(p,parse_dates=['timestamp']);a=df[data.columns].to_numpy()
            assert df.shape==(289,218) and list(df)==['timestamp',*data.columns]
            assert pd.DatetimeIndex(df.timestamp).equals(data.timestamps[1728:]) and np.isfinite(a).all() and (a>=0).all()
            pp=item['predictions']['1728'];assert b.sha(PARENT/pp['path'])==pp['sha256']
            np.testing.assert_allclose(a,np.load(PARENT/pp['path']),rtol=1e-12,atol=1e-8)
            report['csv']={'path':item['csv'],'sha256':b.sha(p)}
        rows.append(report)
        for ref in ['current','q15']:
            r=report[ref];flat.append(dict(candidate=item['name'],route=item['route'],reference=ref,**{k:v for k,v in r.items() if k!='metric_gain_percent'},**r['metric_gain_percent']))
    b.write(ROOT/'runs/independent_audit.json',dict(results=rows,source_sha256=b.sha(__file__),input_manifest_sha256=b.sha(manifest),data=data.fingerprint,historical_not_blind=True))
    pd.DataFrame(flat).to_csv(ROOT/'runs/independent_audit.csv',index=False)
    preferred=[r for r in rows if r['preferred_five'] and r['route']!='pure_only'];fallback=[r for r in rows if r['fallback_four'] and r['route']!='pure_only']
    pool=preferred or fallback
    chosen=max(pool,key=lambda r:r['current']['mean_gain_percent']) if pool else None
    b.write(ROOT/'runs/retention_decision.json',dict(preferred='five' if preferred else 'four' if fallback else 'keep_previous',candidate=chosen,
        rule='Among pre-frozen candidates, five mean metrics and majority folds first; four fallback, <=2% single-metric guard. No coefficient refit.',
        current_reference=s.CURRENT,submitted=False,old_default_modified=False))
    print(pd.DataFrame(flat).round(6).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);a=p.parse_args();main(a.manifest)
