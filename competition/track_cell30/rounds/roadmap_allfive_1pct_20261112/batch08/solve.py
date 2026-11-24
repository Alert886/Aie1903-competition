"""Conditioned exact-risk SOCP in the existing isolated conic environment."""
import json,time,platform
from pathlib import Path
import numpy as np
import cvxpy as cp
import clarabel

HERE=Path(__file__).resolve().parent

def scores(y,p):
    e=abs(p-y)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in (y>0,y>=3e5,y>=1e6)]])

def main():
    path=HERE/'selection.json'
    if path.exists():raise FileExistsError(path)
    begin=time.perf_counter();cases=[]
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as bank:
        for o in (861,1150):cases.append((o,bank[f'{o}_y'].ravel(),bank[f'{o}_p'].ravel(),bank[f'{o}_d'].reshape(-1,15)))
    beta=cp.Variable(15);gain=cp.Variable();constraints=[beta>=-.5,beta<=.5,cp.norm1(beta)<=1,gain>=0,gain<=.1]
    checks=[];expressions=[];absolutes=[];gammas=[];refs=[]
    for o,y,p,d in cases:
        ref=scores(y,p);refs.append(ref);n=len(y);a=np.zeros((4,n));a[0]=1/(n*ref[0])
        for i,m in enumerate((y>0,y>=3e5,y>=1e6),1):a[i,m]=100/(m.sum()*y[m]*ref[i+1])
        gamma=np.maximum(a.max(0),1/(np.sqrt(n)*ref[1]));gammas.append(gamma)
        error=cp.multiply(gamma,p-y+d@beta);absolute=cp.Variable(n,nonneg=True);absolutes.append(absolute)
        vals=cp.hstack([(a[0]/gamma)@absolute,cp.norm(cp.multiply(1/(gamma*np.sqrt(n)*ref[1]),error),2),
                       *[(a[i]/gamma)@absolute for i in range(1,4)]])-1
        expressions.append(vals);constraints += [absolute>=error,absolute>=-error,vals<=-gain]
    for w in (np.zeros(15),np.linspace(-.01,.01,15)):
        beta.value=w
        for (_,y,p,d),gamma,absolute,expression,ref in zip(cases,gammas,absolutes,expressions,refs):
            absolute.value=abs(gamma*(p-y+d@w))
            checks.append(float(np.max(abs(expression.value-(scores(y,p+d@w)/ref-1)))))
    assert max(checks)<=1e-12,checks
    problem=cp.Problem(cp.Minimize(-gain+1e-4*cp.sum_squares(beta)),constraints)
    assert problem.is_dcp()
    print('CONIC preflight passed; start2-window15-direction solve',flush=True)
    problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend='SCIPY',verbose=False,max_iter=200,
                  tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
    if beta.value is None or gain.value is None:raise RuntimeError('No candidate returned: '+str(problem.status))
    w=np.asarray(beta.value,float).ravel();g=float(gain.value);fitrows={};worst=0.;minimum=1.
    for (o,y,p,d),ref in zip(cases,refs):
        ratio=scores(y,p+d@w)/ref-1;fitrows[str(o)]={'before':ref.tolist(),'after':scores(y,p+d@w).tolist(),'gain_pct':(-100*ratio).tolist()}
        worst=max(worst,float(np.max(ratio+g)));minimum=min(minimum,float(-ratio.max()))
    worst=max(worst,float(max(abs(w))-.5),float(abs(w).sum()-1),-g,g-.1,0.)
    success=bool(problem.status==cp.OPTIMAL and np.isfinite(w).all() and worst<=1e-8)
    result={'weights':w.tolist(),'status':str(problem.status),'fit_success':success,'actual_max_violation':worst,
       'minimum_fit_gain_pct':100*minimum,'gain_variable_fraction':g,'L1':float(abs(w).sum()),'fit':fitrows,
       'eligible_before1439':bool(success and minimum>=.001),'preflight_errors':checks,'iterations':int(problem.solver_stats.num_iters),
       'seconds':time.perf_counter()-begin,'environment':{'python':platform.python_version(),'numpy':np.__version__,'cvxpy':cp.__version__,'clarabel':clarabel.__version__},
       'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False}
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','fit_success','minimum_fit_gain_pct','L1','iterations','seconds','eligible_before1439')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
