"""Targeted follow-up to the confidence gate's measured >3m MSE damage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from cdf_joint import OS,H,EVAL,resolved,score,masses,decisions,grad_stats
from pareto_projection import risks
P=Path(__file__).resolve().parent
ARMS=['middle_confidence','model_mse_guard']


def main():
    plan={'reason':'Confidence-gated 1m action improves all three relative errors but its >3m target cohort adds 3.4146e9 to pooled MSE; target this specific failure.',
          'prior':'Not a new 1m-3m idea: old soft-band mixing was tried. Difference is a calibrated predictive probability gate around the current native conditional-risk action.',
          'arms':ARMS,'same_bound_and_blend':[.2,.25],
          'middle_confidence':'Existing gate times max(1-2*P(Y>=3m),0)^2; 3m is the existing diagnostic flow boundary, no threshold/exponent sweep.',
          'model_mse_guard':'Existing gated action is active only if its conditional model-distribution MSE is nonincreasing; no true target is used.',
          'evaluation':'Reused same three windows. This adaptive follow-up is exploratory, never a fresh blind test.'}
    (P/'peak_protected_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(P/'inputs/weekday.csv').iloc[:,1:].to_numpy(float)
    bank=dict(np.load(P/'inputs/parent_native.npz'));preds={};diag={}
    for o in OS[1:]:
        b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];ix,ch=resolved(o)
        ref=score(y[np.array(ix)-290],np.stack([bank[f'latest_{s}'][h] for s,h in ch]))
        m,_=masses(o,bank,y,'group');act=decisions(q,m,b,ref)['mask1m']
        gate=np.maximum(2*(m*(q>=1e6)).sum(0)-1,0)**2
        delta=.25*gate*np.clip(act-b,-.2*b,.2*b)
        upper=np.maximum(1-2*(m*(q>=3e6)).sum(0),0)**2
        mse_b=risks(q,m,b)[1];mse_p=risks(q,m,b+delta)[1]
        follow={'middle_confidence':b+delta*upper,'model_mse_guard':b+delta*(mse_p<=mse_b)}
        diag[str(o)]={}
        for arm,p in follow.items():
            preds[f'{arm}_{o}']=p
            diag[str(o)][arm]={'changed_fraction':float(np.mean(abs(p-b)>1e-6))}
    result={'plan':plan,'activation':diag,'candidates':{}}
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL])
    for arm in ARMS:
        rows={}
        for o in EVAL:
            yt=y[o-290:o-290+H];b=bank[f'latest_{o}'];p=preds[f'{arm}_{o}']
            rows[str(o)]={'metrics':score(yt,p).tolist(),'gain_pct':(100*(1-score(yt,p)/score(yt,b))).tolist(),'initial_loss_directional_derivative':grad_stats(yt,b,p)}
        pp=np.concatenate([preds[f'{arm}_{o}'] for o in EVAL])
        rows['pooled']={'metrics':score(yy,pp).tolist(),'gain_pct':(100*(1-score(yy,pp)/score(yy,bb))).tolist()}
        bands={}
        for lo,hi in [(0,3e5),(3e5,1e6),(1e6,3e6),(3e6,float('inf'))]:
            k=(yy>=lo)&(yy<hi)
            bands[str(int(lo))]={'count':int(k.sum()),'MAE_change_contribution':float((abs(pp-yy)-abs(bb-yy))[k].sum()/yy.size),'MSE_change_contribution':float(((pp-yy)**2-(bb-yy)**2)[k].sum()/yy.size)}
        rows['true_bands_diagnostic_only']=bands;result['candidates'][arm]=rows
        print(arm,rows['pooled'],flush=True)
    np.savez_compressed(P/'peak_protected_predictions.npz',**preds)
    (P/'peak_protected_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
