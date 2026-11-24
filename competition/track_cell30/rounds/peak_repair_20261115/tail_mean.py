"""Add a small tail-mean direction without removing the retained middle action."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,masses,middle,summarize
ARMS=['native_peak_mean','empirical_tail_mean']


def tail_excess(o,bank,y):
    ix,ch=resolved(o)
    b=bank[f'latest_{o}']
    if not ix:return np.zeros_like(b),{'max_target':None}
    oldb=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);yt=y[np.array(ix)-290]
    q=np.stack([bank[f'quantiles_{s}'][:,h] for s,h in ch],axis=1)
    last_boundary=(q[-2]+q[-1])/2
    # Signed within-last-bin correction includes both over- and under-estimated atoms.
    relative=(yt-q[-1])/np.maximum(oldb,1e5)*(yt>last_boundary)
    global_mean=relative.mean();out=np.full(b.shape,global_mean)
    oldgroup=np.searchsorted([3e5,1e6,3e6],oldb);group=np.searchsorted([3e5,1e6,3e6],b)
    stats=[]
    for k in range(4):
        mask=oldgroup==k;n=int(mask.sum());shrink=min(.5,n/(n+4000))
        value=relative[mask].mean() if n else global_mean
        out[group==k]=(1-shrink)*global_mean+shrink*value
        stats.append({'band':k,'count':n,'relative_tail_residual':float(value),'shrink':shrink})
    return .5*out*np.maximum(b,1e5),{'max_target':max(ix),'min_target':min(ix),'groups':stats,'global_relative':float(global_mean)}


def main():
    plan={'arms':ARMS,'anchor':'unchanged middle_confidence','peak_probability':'group-calibrated forecast P(Y>=3m), squared',
          'correction':'.25 * Ppeak^2 * clip(max(mean - parent,0),0,.2*parent)',
          'tail_mean':'Native atom mean plus a half-weight, prefix-estimated signed residual of the last quantile bin; flow groups use the existing min(.5,n/(n+4000)) shrinkage.',
          'reason':'Dropping downward corrections helps RMSE but loses relative-error gains. Add independent positive peak information instead. Native finite atoms cannot represent arbitrarily large observed exceedances.',
          'no_oracle':'Historical observed tails are calibration labels only; query gate and correction use predicted atoms and frozen past calibration.',
          'selection':'Two predeclared mechanisms, unchanged cap/blend. No search of thresholds or strength on reused evaluation windows.'}
    (P/'tail_mean_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));preds={};provenance={}
    for o in OS:
        b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];m,_=masses(o,bank,y[:o-290],'group');mu=(m*q).sum(0);gate=(m*(q>=3e6)).sum(0)**2
        tail,info=tail_excess(o,bank,y[:o-290]);provenance[str(o)]=info
        anchor=middle(o,bank,y[:o-290]);preds[f'middle_{o}']=anchor
        for arm,mean in [('native_peak_mean',mu),('empirical_tail_mean',mu+tail)]:
            direction=.25*gate*np.clip(mean-b,0,.2*b)
            preds[f'{arm}_{o}']=anchor+direction
        print(o,'tail ratio',np.quantile(tail/np.maximum(b,1),[0,.5,.99]).tolist(),flush=True)
    result={'plan':plan,'provenance':provenance,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'tail_mean_predictions.npz',**preds)
    (P/'tail_mean_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
