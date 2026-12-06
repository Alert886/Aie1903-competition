"""Protect low forecasts and calibrate event probabilities on prior issued forecasts."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import isotonic_regression
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize
ARMS=['event_flow_protected','event_calibrated_flow']
EDGES=np.array([0,.01,.03,.05,.1,.2,.4,.7,1.000001])


def calibrate(o,rawprob,y):
    # Skip cold336 which is a different native fallback, not a trained event model.
    ix,ch=resolved(o);rows=[(i,s,h) for i,(s,h) in zip(ix,ch) if s>=625]
    if not rows:return rawprob[str(o)].copy(),{'fitted':False,'reason':'no earlier learned event probabilities'}
    pp=np.stack([rawprob[str(s)][h] for i,s,h in rows]).ravel();lab=np.stack([y[i-290]>=3e6 for i,s,h in rows]).ravel()
    group=np.clip(np.searchsorted(EDGES,pp,side='right')-1,0,len(EDGES)-2);xx=[];vv=[];ww=[];stats=[]
    for g in range(len(EDGES)-1):
        mask=group==g;n=int(mask.sum())
        if not n:continue
        # Jeffreys smoothing; no zeros inferred from a finite sample.
        empirical=(float(lab[mask].sum())+.5)/(n+1)
        xx.append(float(pp[mask].mean()));vv.append(empirical);ww.append(n)
        stats.append({'bin':g,'n':n,'events':int(lab[mask].sum()),'forecast_average':xx[-1],'smoothed_rate':empirical})
    fitted=isotonic_regression(vv,weights=ww).x
    assert np.all(np.diff(fitted)>=0) and np.all((fitted>=0)&(fitted<=1))
    p=np.interp(rawprob[str(o)].ravel(),xx,fitted).reshape(H,30)
    return p,{'fitted':True,'max_target':max(v[0] for v in rows),'bins':stats,'x_thresholds':xx,'y_thresholds':fitted.tolist()}


def main():
    plan={'arms':ARMS,'reason':'Event probability+size repaired RMSE and improved high-mask MAPE, but ordinary MAPE regressed; separate probability-floor miscalibration from unsafe low-flow activation.',
          'low_flow_gate':'expit(log(parent/1m)/.35)^2, uses the existing 1m threshold and width, no tuning',
          'probability_calibration':'Fixed eight probability bins, Jeffreys event rates, monotone interpolation; fit only earlier issued learned-event forecasts whose targets are already observed, exclude cold336 fallback',
          'correction':'middle+.25*flow_gate*clip((1-p_cal)*native_body_mean+p_cal*learned_tail_mean-native_mean,-.2parent,.2parent)',
          'selection':'Two fixed paired arms. No test-label gates, no outer calibration, no threshold sweep.'}
    (P/'event_calibration_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));raw=dict(np.load(P/'peak_event_probability.npz'));preds={};fits={};calprobs={}
    for o in OS:
        b=bank[f'latest_{o}'];anchor=middle(o,bank,y[:o-290]);g=expit(np.log(np.maximum(b,1)/1e6)/.35)**2
        if o==336:
            for arm in ARMS:preds[f'{arm}_{o}']=anchor.copy()
            continue
        pc,info=calibrate(o,raw,y[:o-290]);fits[str(o)]=info;calprobs[str(o)]=pc
        for arm,pi in [('event_flow_protected',raw[str(o)]),('event_calibrated_flow',pc)]:
            mu=(1-pi)*raw[f'body_{o}']+pi*raw[f'tail_prediction_{o}']
            preds[f'{arm}_{o}']=anchor+.25*g*np.clip(mu-raw[f'native_mean_{o}'],-.2*b,.2*b)
    diagnosis={}
    for o in EVAL:
        label=y[o-290:o-290+H]>=3e6
        diagnosis[str(o)]={'uncalibrated_brier':float(np.mean((raw[str(o)]-label)**2)),'calibrated_brier':float(np.mean((calprobs[str(o)]-label)**2))}
    result={'plan':plan,'fits':fits,'event_validation':diagnosis,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'event_calibration_predictions.npz',**preds);np.savez_compressed(P/'calibrated_event_probabilities.npz',**calprobs);(P/'event_calibration_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
