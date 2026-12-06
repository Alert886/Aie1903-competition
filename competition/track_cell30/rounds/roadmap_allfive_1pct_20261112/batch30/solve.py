import json,time
from pathlib import Path
import numpy as np
import cvxpy as cp
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def scores(y,p):
    e=abs(y-p);return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in (y>0,y>=3e5,y>=1e6)]])

def solve(arm,data):
    dest=HERE/f'{arm}.json'
    if dest.exists():raise FileExistsError(dest)
    started=time.perf_counter();w=cp.Variable(11);gain=cp.Variable();constraints=[w>=-.5,w<=.5,cp.norm1(w)<=1,gain>=0,gain<=.1];cases=[];bounds=[]
    for o in (861,1150):
        y0=data[f'{o}_y'];parents={n:data[f'{o}_{n}'] for n in ('source','R65','R81')};full=data[f'{o}_d'];off=data[f'{o}_off']
        for scenario,d0 in [('full',full)]+([] if np.array_equal(full,off) else [('off',off)]):
            d=d0.reshape(-1,11);bound=.15*np.minimum.reduce(list(parents.values())).ravel();bounds.append((o,scenario,d,bound))
            constraints += [(d/bound[:,None])@w<=1,(d/bound[:,None])@w>=-1]
            populations=[(name,'all',np.ones(30,bool)) for name in parents]
            if arm=='protected':populations += [('source',str(g),data['cell_groups']==g) for g in range(3)]
            for name,group,mask in populations:
                y=y0[:,mask].ravel();p=parents[name][:,mask].ravel();d=d0[:,mask].reshape(-1,11);ref=scores(y,p);n=len(y);a=np.zeros((4,n));a[0]=1/(n*ref[0])
                for i,m in enumerate((y>0,y>=3e5,y>=1e6),1):a[i,m]=100/(m.sum()*y[m]*ref[i+1])
                gamma=np.maximum(a.max(0),1/(np.sqrt(n)*ref[1]));error=cp.multiply(gamma,p-y+d@w);absolute=cp.Variable(n,nonneg=True)
                expression=cp.hstack([(a[0]/gamma)@absolute,cp.norm(cp.multiply(1/(gamma*np.sqrt(n)*ref[1]),error),2),*[(a[i]/gamma)@absolute for i in range(1,4)]])-1
                target=-gain if name=='source' and group=='all' and scenario=='full' else (-.001 if name=='source' and group=='all' else -1e-7)
                constraints += [absolute>=error,absolute>=-error,expression<=target];cases.append((o,scenario,name,group,y,p,d,ref,gamma,absolute,expression))
    checks=[]
    for beta in (np.zeros(11),np.linspace(-.001,.001,11)):
        w.value=beta
        for *_,y,p,d,ref,gamma,absolute,expression in cases:
            absolute.value=abs(gamma*(p-y+d@beta));checks.append(float(np.max(abs(expression.value-(scores(y,p+d@beta)/ref-1)))))
    assert max(checks)<1e-12
    problem=cp.Problem(cp.Minimize(-gain+1e-4*cp.sum_squares(w)+1e-6*cp.norm1(w)),constraints)
    print('START',arm,len(cases),'populations;2realFITdates',flush=True)
    problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend='SCIPY',verbose=False,max_iter=200,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
    result={'arm':arm,'status':str(problem.status),'seconds':time.perf_counter()-started,'accepted_upgrade':False,'official_submission':False,'late1439_built_or_scored':False}
    if w.value is None or gain.value is None:result.update({'candidate_output_eligible':False,'failure':'No returned finite candidate; no retry'})
    else:
        beta=np.asarray(w.value).ravel();reports={};minimum=1.;fallback=1.;legacy=1.;groupminimum=1.;clips={}
        for o,scenario,name,group,y,p,d,ref,*_ in cases:
            delta=d@beta;limited=np.clip(delta,-.15*p,.15*p);g=100*(1-scores(y,p+limited)/ref);key=f'{o}_{scenario}_{name}_{group}'
            reports[key]={'gain_pct':g.tolist(),'before':ref.tolist(),'after':scores(y,p+limited).tolist()};clips[key]=int(np.count_nonzero(limited!=delta))
            if group!='all':groupminimum=min(groupminimum,float(g.min()))
            elif name!='source':legacy=min(legacy,float(g.min()))
            elif scenario=='full':minimum=min(minimum,float(g.min()))
            else:fallback=min(fallback,float(g.min()))
        budget={f'{o}_{scenario}':float(np.max(abs(d@beta)/bound)) for o,scenario,d,bound in bounds}
        violation=max(0.,abs(beta).max()-.5,abs(beta).sum()-1,max(budget.values())-1)
        eligible=bool(np.isfinite(beta).all() and violation<=1e-8 and minimum>=.1 and fallback>=.1 and legacy>=-1e-10 and (arm!='protected' or groupminimum>=-1e-10))
        result.update({'weights':beta.tolist(),'auxiliary_gain_value':float(gain.value),'optimality_certified_by_status':str(problem.status)=='optimal',
            'minimum_fullFIT_gain_pct':minimum,'minimum_fallback_gain_pct':fallback,'minimum_legacy_gain_pct':legacy,
            'minimum_group_gain_pct':groupminimum if arm=='protected' else None,'reports':reports,'physical_budget_fraction':budget,
            'L1':float(abs(beta).sum()),'physical_box_L1_violation':float(violation),'deployed_clip_counts':clips,
            'candidate_output_eligible':eligible,'preflight_max_error':max(checks),'iterations':int(problem.solver_stats.num_iters)})
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('reports','weights','deployed_clip_counts','physical_budget_fraction')},ensure_ascii=False),flush=True)
    return result

def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    assert (HERE/'PREDECLARED.json').exists()
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as f:data={k:f[k].copy() for k in f.files}
    matched=solve('matched',data);protected=solve('protected',data)
    dest.write_text(json.dumps({'matched_diagnostic':matched,'protected':protected,'eligible_before1439':protected['candidate_output_eligible'],
        'chosen_before1439':'protected' if protected['candidate_output_eligible'] else None,
        'matched_never_fallback':True,'accepted_upgrade':False,'official_submission':False},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
