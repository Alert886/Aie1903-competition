"""Outer-label first-order ceiling for this finite convex hull; NEVER deployment."""
import json
import numpy as np
from scipy.optimize import linprog
from common import P,EVAL,H,score,load


def derivatives(y,a,d):
    n=y.size;e=a-y;ref=score(y,a);sg=np.sign(e)
    rows=[np.mean(sg[:,None]*d,axis=0)/ref[0],np.mean(e[:,None]*d,axis=0)/ref[1]**2]
    for mask,j in [(np.ones(n,dtype=bool),2),(y>=3e5,3),(y>=1e6,4)]:rows.append(100*np.mean(sg[mask,None]*d[mask]/y[mask,None],axis=0)/ref[j])
    return -100*np.stack(rows)


def main():
    y,_,_,anchor,_=load();names=[];pb=[]
    # Freeze the diagnostic universe before the later daily-clock feature experiments.
    for stem in ['cost_event','frozen_calibration','multistate','prior_offset','residual_hurdle','stoploss']:
        f=P/f'{stem}_results.json'
        meta=json.loads(f.read_text());source=f.with_name(f.name.replace('_results.json','_predictions.npz'))
        if not source.exists():continue
        bank=np.load(source)
        for name in meta.get('candidates',{}):
            if name=='control':continue
            names.append(name);pb.append(np.concatenate([bank[f'{name}_{o}'].ravel() for o in EVAL]))
    yy=np.concatenate([y[o-290:o-290+H].ravel() for o in EVAL]);a=np.concatenate([anchor[f'balanced_event_calibration_{o}'].ravel() for o in EVAL]);d=np.stack(pb,-1)-a[:,None]
    J=derivatives(yy,a,d);bounds=[(0,1)]*len(names)+[(None,None)]
    def solve(extra):
        constraints=np.vstack([np.column_stack([-J,np.ones(5)]),np.r_[np.ones(len(names)),0]])
        rhs=np.r_[np.zeros(5),1]
        if extra is not None:constraints=np.vstack([constraints,np.column_stack([-extra,np.zeros(len(extra))])]);rhs=np.r_[rhs,np.zeros(len(extra))]
        res=linprog(np.r_[np.zeros(len(names)),-1],A_ub=constraints,b_ub=rhs,bounds=bounds,method='highs')
        assert res.success and np.max(constraints@res.x-rhs)<1e-7
        w=res.x[:-1];actual=100*(1-score(yy,a+d@w)/score(yy,a))
        return {'first_order_upper_bound_min_gain_pct':float(res.x[-1]),'outer_label_diagnostic_weights_NOT_FOR_DEPLOYMENT':{k:float(v) for k,v in zip(names,w) if v>1e-8},'diagnostic_actual_gains_pct':actual.tolist(),'solver':res.message}
    perday=[]
    for k,o in enumerate(EVAL):
        sl=slice(k*H*30,(k+1)*H*30);perday.append(derivatives(yy[sl],a[sl],d[sl])[1])
    result={'scope':'Uses outer labels only to bound this fixed14-candidate convex hull. Not a fitted deployable model, not global impossibility, and no formal CSV or predictions are produced.',
            'reason':'Each normalized improvement is concave in mixture weights, so g(w)<=g(0)+J(0)w=Jw. A first-order maximin LP is a necessary upper bound on simultaneous finite gains.',
            'candidate_count':len(names),'pooled':solve(None),'with_each_window_RMSE_nonregression':solve(np.stack(perday))}
    (P/'hull_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
