"""One frozen population-metric calibration, fitted only on mature past labels.

Three smooth predicted-load gates, L2 regularization, +/-5% coefficient bounds.
Duplicates across rolling forecasts share one timestamp's statistical weight.
Unobserved leads are left unchanged. This is a calibration experiment, not a
novel algorithm claim or an independent validation set.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from common import *

ORIGINS=[576,720,864,1008,1152,1439]


def features(b):
    a=1/(1+(THRESHOLDS[0]/np.maximum(b,1))**4)
    z=1/(1+(THRESHOLDS[1]/np.maximum(b,1))**4)
    return np.stack([1-a,a-z,z],-1)


def calibrate(values, forecasts, origin):
    # Prefix contract: caller cannot accidentally pass post-origin ground truth.
    assert len(values)==origin
    base=forecasts[origin]
    old=[o for o in sorted(forecasts) if o<origin]
    if not old:
        return base.copy(),dict(beta=[0.,0.,0.],visible_times=0,max_label=None)
    ys=[];bs=[];ts=[];leads=[]
    for o in old:
        length=min(289,origin-o)
        ys.append(values[o:o+length]);bs.append(forecasts[o][:length])
        ts.extend(range(o,o+length));leads.extend(range(length))
    timestamps=np.array(ts)
    unique,counts=np.unique(timestamps,return_counts=True)
    weight=1/counts[np.searchsorted(unique,timestamps)]
    y=np.concatenate(ys);b=np.concatenate(bs);f=features(b)
    w=np.broadcast_to(weight[:,None],b.shape)
    # Gate values depend on forecasts only, not actual targets or target masks.
    jac=b[...,None]*f
    masks=[y>0,y>=THRESHOLDS[0],y>=THRESHOLDS[1]]
    def terms(beta):
        e=b+np.einsum('nck,k->nc',jac,beta)-y
        absolute=abs(e);sgn=np.sign(e)
        den=w.sum();rmse=np.sqrt(np.sum(w*e**2)/den)
        scores=[np.sum(w*absolute)/den,rmse]
        gradients=[np.einsum('nc,nck->k',w*sgn,jac)/den,
                   np.einsum('nc,nck->k',w*e,jac)/(den*max(rmse,1e-12))]
        for mask in masks:
            wm=w*mask;den=wm.sum()
            if den==0:
                scores.append(0.);gradients.append(np.zeros(3));continue
            q=wm/np.maximum(y,1e-12)*100/den
            scores.append(np.sum(q*absolute))
            gradients.append(np.einsum('nc,nck->k',q*sgn,jac))
        return np.array(scores),np.array(gradients)
    scale=terms(np.zeros(3))[0]
    active=scale>1e-12
    def objective(beta):
        score,gradient=terms(beta)
        return (score[active]/scale[active]).mean()+5*np.dot(beta,beta), (gradient[active]/scale[active,None]).mean(0)+10*beta
    solution=minimize(objective,np.zeros(3),jac=True,method='L-BFGS-B',bounds=[(-.05,.05)]*3,
                      options=dict(maxiter=200,ftol=1e-12,gtol=1e-7,maxls=40))
    # A failed numerical solve is rejected, never recorded as a successful fit.
    beta=solution.x if solution.success and solution.fun<=1+1e-9 else np.zeros(3)
    correction=features(base)@beta
    known_leads=np.unique(leads)
    correction[~np.isin(np.arange(289),known_leads)]=0
    return base*(1+correction),dict(beta=beta.tolist(),visible_times=len(unique),
                max_label=int(timestamps.max()),sources=old,known_leads=len(known_leads),
                solver_success=bool(solution.success),message=str(solution.message),
                regularized_training_objective=float(solution.fun))


def run(reference):
    d=Data();directory=RUN/'online_recalibration_20261101'/reference
    registration=dict(reference=reference,origins=ORIGINS,L2=5,coefficient_bound=.05,
          features='three predicted-load gates',one_timestamp_total_weight=1,
          unknown_lead_change=0,source=sha(__file__),exposed_history=True)
    path=directory/'registration.json'
    if path.exists():assert read(path)==registration
    else:write(path,registration)
    if reference=='first' and TRACK=='cell30':
        load=lambda o:np.load(ROOT.parent/'portal_cell30_20261031/followup/runs'/f'prediction_{o}.npy')
    else:load=lambda o:np.load(RUN/'reference_recovery_20261101'/f'{reference}_{o}.npy')
    forecasts={o:load(o) for o in [*ORIGINS,1728]}
    records=[];scores=[];refs=[]
    for o in [*ORIGINS,1728]:
        p,info=calibrate(d.values[:o].copy(),{k:v for k,v in forecasts.items() if k<=o},o)
        assert info['max_label'] is None or info['max_label']<o
        np.save(directory/f'prediction_{o}.npy',p)
        records.append(dict(origin=o,**info))
        if o!=1728:
            scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,forecasts[o]))
    result=compare(scores,refs)
    write(directory/'result.json',dict(comparison=result,records=records,scores=scores,references=refs,
          qualifies_historical=qualifies(result,len(ORIGINS)),goal_1pct=result['gain_percent']>=1 and qualifies(result,len(ORIGINS)),
          warning='Exploratory previously exposed intervals; not a hidden-test gain.'))
    print(TRACK,reference,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',choices=['first','latest'],default='latest')
    run(p.parse_args().reference)
