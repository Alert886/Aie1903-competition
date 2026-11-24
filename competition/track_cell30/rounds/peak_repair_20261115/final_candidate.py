"""Fixed equal ensemble of frequency and severity calibration; no weight search."""
import json
import numpy as np
import pandas as pd
from asymmetric import P,OLD,OS,H,EVAL,score,middle,summarize


def row_stats(y,p):
    e=abs(p-y);m3=y>=3e5;m6=y>=1e6
    return np.stack([e.sum(1),(e*e).sum(1),(e/y).sum(1),(e/y*m3).sum(1),(e/y*m6).sum(1),np.full(H,30),m3.sum(1),m6.sum(1)],-1)


def metrics(s):
    return np.stack([s[...,0]/s[...,5],np.sqrt(s[...,1]/s[...,5]),100*s[...,2]/s[...,5],100*s[...,3]/s[...,6],100*s[...,4]/s[...,7]],-1)


def bootstrap(y,bank,preds,reps=5000):
    rng=np.random.default_rng(1903);sums={k:np.zeros((reps,8)) for k in ['parent','middle','candidate']}
    for o in EVAL:
        yt=y[o-290:o-290+H]
        rows={'parent':row_stats(yt,bank[f'latest_{o}']),'middle':row_stats(yt,middle(o,bank,y)),
              'candidate':row_stats(yt,preds[f'balanced_event_calibration_{o}'])}
        starts=rng.integers(0,H,size=(reps,25));idx=((starts[:,:,None]+np.arange(12))%H).reshape(reps,-1)[:,:H]
        for k in rows:sums[k]+=rows[k][idx].sum(1)
    cm=metrics(sums['candidate']);out={}
    for k in ['parent','middle']:
        gain=100*(1-cm/metrics(sums[k]))
        out[k]={'gain_pct_95pct_interval':np.quantile(gain,[.025,.975],axis=0).tolist(),'fraction_all_five_positive_in_resamples':float(np.mean(np.all(gain>0,axis=1)))}
    out.update({'method':'Paired circular moving blocks of12 timestamps, all30 Cells kept together, each of3 dates resampled separately; 5000 replicates seed1903',
                'scope':'Conditional descriptive uncertainty on these reused dates; does not correct adaptive candidate selection, create new dates, or estimate an official-success probability.'})
    return out


def main():
    plan={'candidate':'balanced_event_calibration','formula':'.5*event_calibrated_flow+.5*severity_mean_calibration',
          'weights':[.5,.5],'weight_search':False,
          'reason':'Frequency and squared-loss severity calibration optimize different estimates; take the fixed equal prediction average, preserving the bounded forecasting rule.',
          'selection_exposure':'This integration follows exploratory component results on reused dates. Equal averaging removes a fitted mixture coefficient but does not eliminate selection bias.',
          'evaluation':'Freeze recipe before computing paired block uncertainty; report per-window results and preserve both positive and negative evidence.'}
    (P/'final_candidate_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'))
    a=np.load(P/'event_calibration_predictions.npz');b=np.load(P/'severity_calibration_predictions.npz')
    preds={f'balanced_event_calibration_{o}':.5*a[f'event_calibrated_flow_{o}']+.5*b[f'severity_mean_calibration_{o}'] for o in OS}
    result={'plan':plan,'candidates':summarize(preds,bank,y,['balanced_event_calibration'])}
    result['uncertainty']=bootstrap(y,bank,preds)
    np.savez_compressed(P/'final_candidate_predictions.npz',**preds);(P/'final_candidate_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['uncertainty'],indent=2))


if __name__=='__main__':main()
