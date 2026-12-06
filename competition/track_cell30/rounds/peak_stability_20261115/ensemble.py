import json
import numpy as np
from common import P,OS,H,EVAL,score,load,summarize


def row_stats(y,p):
    e=abs(p-y);m3=y>=3e5;m6=y>=1e6
    return np.stack([e.sum(1),(e*e).sum(1),(e/y).sum(1),(e/y*m3).sum(1),(e/y*m6).sum(1),np.full(H,30),m3.sum(1),m6.sum(1)],-1)


def metrics(s):
    return np.stack([s[...,0]/s[...,5],np.sqrt(s[...,1]/s[...,5]),100*s[...,2]/s[...,5],100*s[...,3]/s[...,6],100*s[...,4]/s[...,7]],-1)


def uncertainty(y,bank,anchor,preds,arm):
    rng=np.random.default_rng(1903);reps=5000;sums={k:np.zeros((reps,8)) for k in ['parent','previous','candidate']}
    for o in EVAL:
        yt=y[o-290:o-290+H];data={'parent':bank[f'latest_{o}'],'previous':anchor[f'balanced_event_calibration_{o}'],'candidate':preds[f'{arm}_{o}']}
        starts=rng.integers(0,H,size=(reps,25));ix=((starts[:,:,None]+np.arange(12))%H).reshape(reps,-1)[:,:H]
        for k,p in data.items():sums[k]+=row_stats(yt,p)[ix].sum(1)
    cm=metrics(sums['candidate']);out={}
    for name in ['parent','previous']:
        gains=100*(1-cm/metrics(sums[name]));out[name]={'gain_pct_interval95':np.quantile(gains,[.025,.975],axis=0).tolist(),'all_positive_resample_fraction':float(np.mean(np.all(gains>0,axis=1)))}
    out['scope']='Descriptive paired60min circular blocks within each of3 reused dates,30Cells together,5000samples seed1903. No multiple-selection correction or official-success probability.'
    return out


def main():
    plan=json.loads((P/'ensemble_plan.json').read_text());y,bank,_,anchor,_=load();sources={'previous':anchor}
    for name,stem in [('gap_weighted_event','cost_event'),('daily_clock_event','shape_event'),('daily_forecast_shape_event','shape_event'),('daily_clock_gap_weighted','clock_cost')]:sources[name]=dict(np.load(P/f'{stem}_predictions.npz'))
    preds={}
    for arm,members in plan['arms'].items():
        for o in OS:
            parts=[sources[name][f'balanced_event_calibration_{o}' if name=='previous' else f'{name}_{o}'] for name in members]
            preds[f'{arm}_{o}']=np.mean(parts,axis=0)
    results={'plan':plan,'candidates':summarize(preds,bank,y,anchor,list(plan['arms']))}
    results['uncertainty']={arm:uncertainty(y,bank,anchor,preds,arm) for arm in plan['arms']}
    np.savez_compressed(P/'ensemble_predictions.npz',**preds);(P/'ensemble_results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results['uncertainty'],indent=2))


if __name__=='__main__':main()
