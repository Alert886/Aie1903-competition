"""Exact-risk full/fallback fit; numerical admission uses actual predictions."""
import json,time
from pathlib import Path
import numpy as np
import cvxpy as cp

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def scores(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in (y>0,y>=3e5,y>=1e6)]])

def main():
    out=HERE/'selection.json'
    if out.exists():raise FileExistsError(out)
    assert (HERE/'PREDECLARED.json').exists()
    started=time.perf_counter();w=cp.Variable(39);gain=cp.Variable();constraints=[w>=-.5,w<=.5,gain>=0,gain<=.1];cases=[];bounds=[]
    with np.load(HERE/'fit_inputs.npz',allow_pickle=False) as data:
        for o in (861,1150):
            y=data[f'{o}_y'].ravel();parents={n:data[f'{o}_{n}'].ravel() for n in ('source','R65','R81')}
            full=data[f'{o}_d'].reshape(-1,39);off=data[f'{o}_off'].reshape(-1,39)
            for scenario,d in [('full',full)]+([] if np.array_equal(full,off) else [('off',off)]):
                bound=.15*np.minimum.reduce(list(parents.values()));assert (bound>0).all();bounds.append((o,scenario,d,bound))
                constraints += [(d/bound[:,None])@w<=1,(d/bound[:,None])@w>=-1]
                for name,p in parents.items():
                    ref=scores(y,p);n=len(y);a=np.zeros((4,n));a[0]=1/(n*ref[0])
                    for i,m in enumerate((y>0,y>=3e5,y>=1e6),1):a[i,m]=100/(m.sum()*y[m]*ref[i+1])
                    gamma=np.maximum(a.max(0),1/(np.sqrt(n)*ref[1]));err=cp.multiply(gamma,p-y+d@w);absolute=cp.Variable(n,nonneg=True)
                    expression=cp.hstack([(a[0]/gamma)@absolute,cp.norm(cp.multiply(1/(gamma*np.sqrt(n)*ref[1]),err),2),*[(a[i]/gamma)@absolute for i in range(1,4)]])-1
                    target=-gain if name=='source' and scenario=='full' else (-.001 if name=='source' else -1e-7)
                    constraints += [absolute>=err,absolute>=-err,expression<=target]
                    cases.append((o,scenario,name,y,p,d,ref,gamma,absolute,expression))
    old=read(HERE.parent/'batch12/selection.json');reference=np.r_[old['weights'],np.zeros(20)]
    checks=[]
    for beta in (np.zeros(39),np.linspace(-.001,.001,39),reference*.8):
        w.value=beta
        for *_,y,p,d,ref,gamma,absolute,expression in cases:
            absolute.value=abs(gamma*(p-y+d@beta));checks.append(float(np.max(abs(expression.value-(scores(y,p+d@beta)/ref-1)))))
    assert max(checks)<=1e-12
    problem=cp.Problem(cp.Minimize(-gain+1e-4*cp.sum_squares(w)+1e-6*cp.norm1(w)),constraints)
    print('Conicpreflight',len(cases),'parent/scenario populations, only2realdates,39directions',flush=True)
    problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend='SCIPY',verbose=False,max_iter=200,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
    if w.value is None or gain.value is None:
        out.write_text(json.dumps({'status':str(problem.status),'candidate_output_eligible':False,'accepted_upgrade':False,'official_submission':False,
            'failure':'No returned finite candidate; no solverretry','late1439_built_or_scored':False},indent=2),encoding='utf-8');return
    beta=np.asarray(w.value,float).ravel();g=float(gain.value);reports={};minimum=1.;fallback=1.;legacy=1.;physical=0.;clips={}
    for o,scenario,name,y,p,d,ref,*_ in cases:
        raw=d@beta;delta=np.clip(raw,-.15*p,.15*p);ratio=scores(y,p+delta)/ref-1
        reports[f'{o}_{scenario}_{name}']={'before':ref.tolist(),'after':scores(y,p+delta).tolist(),'gain_pct':(-100*ratio).tolist()}
        clips[f'{o}_{scenario}_{name}']=int(np.count_nonzero(raw!=delta))
        if name=='source':
            if scenario=='full':minimum=min(minimum,float(-ratio.max()))
            else:fallback=min(fallback,float(-ratio.max()))
        else:legacy=min(legacy,float(-ratio.max()))
    budget={}
    for o,scenario,d,bound in bounds:
        use=float(np.max(abs(d@beta)/bound));budget[f'{o}_{scenario}']=use;physical=max(physical,use-1)
    violation=max(0.,physical,float(abs(beta).max()-.5))
    floor=max(.1,float(old['minimum_source_FIT_gain_pct'])+.01)
    eligible=bool(np.isfinite(beta).all() and violation<=1e-8 and minimum*100>=floor and fallback*100>=.1 and legacy*100>=-1e-10)
    result={'weights':beta.tolist(),'status':str(problem.status),'optimality_certified_by_status':str(problem.status)=='optimal','auxiliary_gain_value':g,
        'actual_minimum_source_fullFIT_gain_pct':minimum*100,'actual_minimum_source_fallback_gain_pct':fallback*100,
        'actual_minimum_legacy_gain_pct':legacy*100,'required_fullFIT_gain_pct':floor,'physical_and_box_violation':violation,
        'physical_budget_fraction':budget,'deployed_clip_counts':clips,'fit':reports,'L1_report_only':float(abs(beta).sum()),
        'candidate_output_eligible':eligible,'preflight_max_error':max(checks),'seconds':time.perf_counter()-started,'iterations':int(problem.solver_stats.num_iters),
        'no_optimality_or_capacity_claim_if_uncertified':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','actual_minimum_source_fullFIT_gain_pct','actual_minimum_source_fallback_gain_pct',
        'actual_minimum_legacy_gain_pct','physical_and_box_violation','candidate_output_eligible','seconds')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
