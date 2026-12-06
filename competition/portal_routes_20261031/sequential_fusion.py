"""Shrink a four-member LSTM correction using only already-observed errors.

No per-cell tuning, no SLSQP constraint on future folds, no leaderboard labels.
This is a fixed exploratory procedure on historically exposed public data.
"""
import numpy as np
import argparse
from scipy.optimize import minimize
from common import *

ORIGINS=[576,720,864,1008,1152,1439]
MEMBERS=[('control',500),('regularized_ema',500),('multiresolution',500),('larger',250)]
OUT=RUN/'sequential_fusion_20261101'
STUDY=RUN/'generalization_20261101'


def fit(y,b,d,weights):
    members=d.shape[-1]
    w=np.broadcast_to(weights[:,None],b.shape)
    masks=[y>0,y>=THRESHOLDS[0],y>=THRESHOLDS[1]]
    def scores(beta):
        error=b+np.einsum('tck,k->tc',d,beta)-y
        absolute=np.abs(error);sign=np.sign(error);n=w.sum()
        rmse=np.sqrt(np.sum(w*error**2)/n)
        s=[np.sum(w*absolute)/n,rmse]
        g=[np.einsum('tc,tck->k',w*sign,d)/n,
           np.einsum('tc,tck->k',w*error,d)/(n*max(rmse,1e-12))]
        for mask in masks:
            q=w*mask/np.maximum(y,1e-12)*100/max(np.sum(w*mask),1)
            s.append(np.sum(q*absolute));g.append(np.einsum('tc,tck->k',q*sign,d))
        return np.array(s),np.array(g)
    ref=scores(np.zeros(members))[0];active=ref>1e-12
    def loss(beta):
        s,g=scores(beta)
        return (s[active]/ref[active]).mean()+.1*np.dot(beta,beta), (g[active]/ref[active,None]).mean(0)+.2*beta
    def constraint(beta):return 1.01-scores(beta)[0][active]/ref[active]
    result=minimize(loss,np.zeros(members),jac=True,method='SLSQP',bounds=[(0,.25)]*members,
                    constraints=[dict(type='ineq',fun=lambda x:.25-x.sum()),dict(type='ineq',fun=constraint)],
                    options=dict(maxiter=200,ftol=1e-10))
    ok=bool(result.success and result.fun<=1+1e-9 and result.x.sum()<=.250001 and min(constraint(result.x))>=-1e-6)
    return result.x if ok else np.zeros(members),dict(success=bool(result.success),accepted_fit=ok,message=str(result.message),objective=float(result.fun))


def main(calendar=False):
    data=Data()
    members=[('early_only',500),('early_calendar',500)] if calendar else MEMBERS
    out=RUN/'calendar_fusion_20261101' if calendar else OUT
    recovery=read(RUN/'reference_recovery_20261101/result.json')
    register=dict(members=members,seed=42,weight_sum_cap=.25,residual_clip=.25,L2=.1,
          mature_training_metric_regression_cap=.01,per_cell_weights=False,
          choice_note='Calendar500 fixed before calendar experiments; larger250 selected after Cell30 diagnostics; all history previously exposed',source=sha(__file__))
    path=out/'registration.json'
    # JSON encodes tuples as lists.
    register['members']=[list(x) for x in members]
    if path.exists():assert read(path)==register
    else:write(path,register)
    bases={o:np.load(RUN/'reference_recovery_20261101'/f'latest_{o}.npy') for o in [*ORIGINS,1728]}
    directions={}
    for o,b in bases.items():
        paths=[RUN/'calendar_lstm_20261101'/name/str(o)/f'prediction{step}.npy' if calendar else STUDY/name/'s42'/str(o)/f'prediction{step}.npy' for name,step in members]
        ps=[np.load(p) for p in paths]
        directions[o]=np.stack([np.clip(p-b,-.25*b,.25*b) for p in ps],axis=-1)
    rows=[];scores=[];refs=[]
    for o in [*ORIGINS,1728]:
        past=[s for s in ORIGINS if s<o]
        if not past:
            p=bases[o];info=dict(weights=[0.]*len(members),max_label=None)
        else:
            labels=[];bs=[];ds=[];timestamps=[];support=[]
            for s in past:
                count=min(289,o-s)
                labels.append(data.values[s:s+count]);bs.append(bases[s][:count]);ds.append(directions[s][:count])
                timestamps.extend(range(s,s+count));support.extend(range(count))
            times=np.array(timestamps);unique,counts=np.unique(times,return_counts=True)
            weight=1/counts[np.searchsorted(unique,times)]
            beta,solver=fit(np.concatenate(labels),np.concatenate(bs),np.concatenate(ds),weight)
            delta=directions[o]@beta
            delta[~np.isin(np.arange(289),support)]=0
            p=bases[o]+delta
            info=dict(weights=beta.tolist(),max_label=int(times.max()),unique_visible_timestamps=len(unique),**solver)
            assert info['max_label']<o
        np.save(out/f'prediction_{o}.npy',p)
        rows.append(dict(origin=o,**info))
        if o<1728:
            scores.append(evaluate(data,o,p));refs.append(evaluate(data,o,bases[o]))
    comparison=compare(scores,refs)
    exact=recovery['latest_csv_replay']['close']
    accepted=qualifies(comparison,len(ORIGINS)) and exact
    write(out/'result.json',dict(comparison=comparison,rows=rows,reference_csv_reproduced=exact,
        qualifies_historical=accepted,goal_1pct=accepted and comparison['gain_percent']>=1,
        scores=scores,references=refs,exposed_history=True))
    if accepted:csv(data,p,out/f'{TRACK}_exploratory_candidate.csv')
    print('CALENDAR_FUSION' if calendar else 'SEQUENTIAL_FUSION',TRACK,comparison,'ACCEPTED',accepted,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--calendar',action='store_true')
    main(parser.parse_args().calendar)
