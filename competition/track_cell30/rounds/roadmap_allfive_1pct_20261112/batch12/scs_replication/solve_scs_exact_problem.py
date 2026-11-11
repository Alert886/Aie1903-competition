"""One joint fit with exact physical output bounds and cross-parent risks."""
import json,time
from pathlib import Path
import numpy as np
import cvxpy as cp
HERE=Path(__file__).resolve().parent

def scores(y,p):
    e=abs(p-y)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in (y>0,y>=3e5,y>=1e6)]])

def main():
    out=HERE/'selection.json'
    if out.exists():raise FileExistsError(out)
    started=time.perf_counter();w=cp.Variable(19);gain=cp.Variable();constraints=[w>=-.5,w<=.5,gain>=0,gain<=.1];cases=[];bounds=[]
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as data:
        for o in (861,1150):
            y=data[f'{o}_y'].ravel();d=data[f'{o}_d'].reshape(-1,19);parents={k:data[f'{o}_{k}'].ravel() for k in ('source','R65','R81')}
            bound=.15*np.minimum.reduce(list(parents.values()));assert (bound>0).all();bounds.append((o,d,bound))
            constraints += [(d/bound[:,None])@w<=1,(d/bound[:,None])@w>=-1]
            for name,p in parents.items():
                ref=scores(y,p);n=len(y);a=np.zeros((4,n));a[0]=1/(n*ref[0])
                for i,m in enumerate((y>0,y>=3e5,y>=1e6),1):a[i,m]=100/(m.sum()*y[m]*ref[i+1])
                gamma=np.maximum(a.max(0),1/(np.sqrt(n)*ref[1]));error=cp.multiply(gamma,p-y+d@w);absolute=cp.Variable(n,nonneg=True)
                expression=cp.hstack([(a[0]/gamma)@absolute,cp.norm(cp.multiply(1/(gamma*np.sqrt(n)*ref[1]),error),2),*[(a[i]/gamma)@absolute for i in range(1,4)]])-1
                constraints += [absolute>=error,absolute>=-error,expression<=(-gain if name=='source' else 0.)]
                cases.append((o,name,y,p,d,ref,gamma,absolute,expression))
    checks=[]
    for beta in (np.zeros(19),np.linspace(-.001,.001,19)):
        w.value=beta
        for _,_,y,p,d,ref,gamma,absolute,expression in cases:
            absolute.value=abs(gamma*(p-y+d@beta));checks.append(float(np.max(abs(expression.value-(scores(y,p+d@beta)/ref-1)))))
    assert max(checks)<=1e-12
    problem=cp.Problem(cp.Minimize(-gain+1e-4*cp.sum_squares(w)+1e-6*cp.norm1(w)),constraints)
    print('Joint conic preflight passed;19directions,6parent-window risks',flush=True)
    problem.solve(solver=cp.SCS,warm_start=False,canon_backend='SCIPY',verbose=False,max_iters=100000,eps_abs=1e-9,eps_rel=1e-9,normalize=True)
    if w.value is None or gain.value is None:raise RuntimeError(str(problem.status))
    beta=np.asarray(w.value,float).ravel();g=float(gain.value);reports={};violation=max(0,float(abs(beta).max()-.5),-g,g-.1);minimum=1.
    for o,name,y,p,d,ref,*_ in cases:
        ratio=scores(y,p+d@beta)/ref-1
        reports[f'{o}_{name}']={'before':ref.tolist(),'after':scores(y,p+d@beta).tolist(),'gain_pct':(-100*ratio).tolist()}
        violation=max(violation,float(np.max(ratio+(g if name=='source' else 0.))))
        if name=='source':minimum=min(minimum,float(-ratio.max()))
    physical={}
    for o,d,bound in bounds:
        excess=float(np.max(abs(d@beta)/bound)-1);violation=max(violation,excess);physical[str(o)]=float(np.max(abs(d@beta)/bound))
    success=bool(problem.status==cp.OPTIMAL and np.isfinite(beta).all() and violation<=1e-8)
    result={'weights':beta.tolist(),'status':str(problem.status),'fit_success':success,'actual_max_violation':violation,'minimum_source_FIT_gain_pct':100*minimum,
        'L1_report_only':float(abs(beta).sum()),'fit':reports,'physical_budget_fraction_used':physical,'preflight_max_error':max(checks),
        'eligible_before1439':bool(success and minimum>=.001),'seconds':time.perf_counter()-started,'iterations':int(problem.solver_stats.num_iters),
        'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','fit_success','minimum_source_FIT_gain_pct','L1_report_only','actual_max_violation','seconds','eligible_before1439')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
