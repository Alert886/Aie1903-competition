"""Calibrate the conditional mean mixture for squared loss, not event frequency."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import isotonic_regression
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize
from event_calibration import EDGES


def calibrate(o,raw,y):
    ix,ch=resolved(o);rows=[(i,s,h) for i,(s,h) in zip(ix,ch) if s>=625]
    if not rows:return raw[str(o)].copy(),{'fitted':False}
    prob=np.stack([raw[str(s)][h] for i,s,h in rows]).ravel()
    body=np.stack([raw[f'body_{s}'][h] for i,s,h in rows]).ravel()
    tail=np.stack([raw[f'tail_prediction_{s}'][h] for i,s,h in rows]).ravel()
    target=np.stack([y[i-290] for i,s,h in rows]).ravel()
    gap=tail-body;group=np.clip(np.searchsorted(EDGES,prob,side='right')-1,0,len(EDGES)-2);xx=[];vv=[];weights=[];stats=[]
    for g in range(len(EDGES)-1):
        use=(group==g)&(abs(gap)>1)
        if not use.any():continue
        den=np.sum(gap[use]**2);num=np.sum(gap[use]*(target[use]-body[use]));v=num/den
        xx.append(float(prob[use].mean()));vv.append(float(v));weights.append(float(den))
        stats.append({'bin':g,'n':int(use.sum()),'unconstrained_mean_mixture_weight':float(v),'squared_scale_weight':float(den)})
    w=np.array(weights);fit=np.clip(isotonic_regression(vv,weights=w/w.mean()).x,0,1)
    pi=np.interp(raw[str(o)].ravel(),xx,fit).reshape(H,30)
    return pi,{'fitted':True,'max_target':max(r[0] for r in rows),'bins':stats,'x_thresholds':xx,'mixture_weight_thresholds':fit.tolist()}


def main():
    plan={'arm':'severity_mean_calibration','same_fixed_bins':EDGES.tolist(),
          'derivation':'Given known past forecast body m0 and tail m1, squared-loss calibration solves sum_i[m0_i+a(p_i)*(m1_i-m0_i)-y_i]^2. Per-bin unconstrained a=sum(gap*(y-m0))/sum(gap^2); use weighted isotonic regression and clip a to[0,1].',
          'interpretation':'a is a conditional-mean mixture coefficient, NOT a calibrated probability. Larger event magnitudes affect squared loss via gap^2.',
          'causality':'Only earlier issued event-model outputs with target<origin, cold336 excluded; same independent temporal replay as probability calibration.',
          'inference':'unchanged flow protection, .25 blend, .2parent cap, and middle anchor',
          'reason':'Frequency-calibrated positive pooled RMSE hides regressions on two later windows; compare loss-aligned tail severity calibration, not another mixture-prior sweep.'}
    (P/'severity_calibration_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));raw=dict(np.load(P/'peak_event_probability.npz'));preds={};fits={}
    for o in OS:
        b=bank[f'latest_{o}'];anchor=middle(o,bank,y[:o-290])
        if o==336:preds[f'severity_mean_calibration_{o}']=anchor;continue
        pi,info=calibrate(o,raw,y[:o-290]);fits[str(o)]=info
        mu=(1-pi)*raw[f'body_{o}']+pi*raw[f'tail_prediction_{o}'];gate=expit(np.log(np.maximum(b,1)/1e6)/.35)**2
        preds[f'severity_mean_calibration_{o}']=anchor+.25*gate*np.clip(mu-raw[f'native_mean_{o}'],-.2*b,.2*b)
    result={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,['severity_mean_calibration'])}
    np.savez_compressed(P/'severity_calibration_predictions.npz',**preds);(P/'severity_calibration_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
