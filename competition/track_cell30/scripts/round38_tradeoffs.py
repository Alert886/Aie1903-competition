"""R36-fixed, history-aware low-capacity gates and explicit three-risk tradeoffs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,evaluate,mature_origins,assert_separate,read,write,sha
from round37_protect import load,risks

OUT=ROOT.parent/'round38_cell30_tradeoffs_20261103'
CAP=.25
REG=.001
SPECS={
    'protected_scale':dict(view='scale',targets=[4],protected=list(range(5)),screen=True),
    'protected_consensus':dict(view='compact',targets=[4],protected=list(range(5)),screen=True),
    'relative_compact':dict(view='compact',targets=[2,3,4],protected=[2,3,4],screen=False),
    'magnitude_compact':dict(view='compact',targets=[0,1,4],protected=[0,1,4],screen=False),
    'relative_experts':dict(view='experts',targets=[2,3,4],protected=[2,3,4],screen=False),
    'magnitude_experts':dict(view='experts',targets=[0,1,4],protected=[0,1,4],screen=False),
}


def high_membership(prefix,o,b):
    assert len(prefix)==o
    global_rate=(prefix>=1e6).mean(0)
    rates=[]
    for h in range(H):
        # Includes only rows BEFORE origin, including for h=288.
        rows=np.arange((o+h)%288,o,288)
        counts=(prefix[rows]>=1e6).sum(0)
        rates.append((counts+2*global_rate)/(len(rows)+2))
    historical=np.stack(rates)
    return .5*historical+.5*b/(b+1e6)


def basis(prefix,o,b,ex,view):
    high=high_membership(prefix,o,b);up=CAP*b*high/1e6
    if view=='scale':return np.stack([-up,up],-1)
    med=np.median(ex[...,[0,1,2,3,4,5,7,8]],axis=-1)
    mean=np.median(ex[...,[6,9]],axis=-1)
    if view=='compact':
        mid=np.clip(med-b,-CAP*b,CAP*b)/1e6
        tail=np.clip(mean-b,-CAP*b,CAP*b)/1e6
        return np.stack([-up,up,mid*(1-high),mid*high,tail*high],-1)
    # Two smooth partitions, each an independent convex budget.
    delta=np.clip(ex-b[...,None],-CAP*b[...,None],CAP*b[...,None])/1e6
    return (np.stack([1-high,high],-1)[...,None]*delta[...,None,:]).reshape(*b.shape,-1)


def fit(blocks,spec,k):
    dim=blocks[0][2].shape[-1]
    budget_groups=2 if spec['view']=='experts' else 1
    group_size=dim//budget_groups
    caps=np.ones(5);caps[[i for i in range(5) if i not in spec['protected']]]=1.05
    scales=[risks(y,b,d,np.zeros(dim))[0].clip(1e-12) for y,b,d in blocks]
    def calc(w):
        vs=[];js=[]
        for (y,b,d),s in zip(blocks,scales):
            v,j=risks(y,b,d,w);vs.append(v/s);js.append(j/s[:,None])
        return np.stack(vs),np.stack(js)
    enabled=np.ones(dim,dtype=bool)
    if spec['screen']:
        # Retain only directions whose initial high-mask gradient is favorable
        # on EVERY mature block. This uses training labels, never outer labels.
        _,j=calc(np.zeros(dim));enabled=np.all(j[:,4,:]<-1e-10,axis=0)
    def objective(z):return z[-1]+REG*np.dot(z[:-1],z[:-1]),np.r_[2*REG*z[:-1],1.]
    def constraints(z):
        v,j=calc(z[:-1]);return np.r_[1-z[:-1].reshape(budget_groups,group_size).sum(1),
                                      (caps-v).ravel(),(z[-1]-v[:,spec['targets']]).ravel()]
    def jac(z):
        v,j=calc(z[:-1]);sums=np.zeros((budget_groups,dim))
        for g in range(budget_groups):sums[g,g*group_size:(g+1)*group_size]=-1
        t=j[:,spec['targets']].reshape(-1,dim)
        return np.concatenate([np.c_[sums,np.zeros(budget_groups)],np.c_[-j.reshape(-1,dim),np.zeros(v.size)],np.c_[-t,np.ones(len(t))]])
    initial=np.r_[np.zeros(dim),1.]
    solution=minimize(objective,initial,jac=True,method='SLSQP',
        bounds=[(0,1) if ok else (0,0) for ok in enabled]+[(0,1)],
        constraints=[dict(type='ineq',fun=constraints,jac=jac)],options={'maxiter':200,'ftol':1e-9})
    accepted=bool(solution.success and np.isfinite(solution.x).all() and min(constraints(solution.x))>=-1e-7)
    return dict(weights=(solution.x[:-1] if accepted else np.zeros(dim)).tolist(),accepted=accepted,
        enabled=enabled.tolist(),solver_success=bool(solution.success),message=str(solution.message),iterations=int(solution.nit),
        training_ratios=calc(solution.x[:-1])[0].tolist(),caps=caps.tolist(),constraint_min=float(min(constraints(solution.x))))


def gate(y,o,base,experts,method):
    spec=SPECS[method];mature=mature_origins(o);assert_separate(mature,[o]);p=base[o].copy()
    if not mature:return p,dict(origin=o,training_origins=[],groups=[])
    ds={s:basis(y[:s],s,base[s],experts[s],spec['view']) for s in mature+[o]}
    records=[]
    for fold in range(5):
        val=np.arange(30)%5==fold;tr=~val
        blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,ds[s][:,tr].reshape(-1,ds[s].shape[-1])) for s in mature]
        model=fit(blocks,spec,experts[o].shape[-1])
        p[:,val]+=1e6*(ds[o][:,val]@np.array(model['weights']))
        records.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.max(abs(p-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-7
    return p,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=records)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();r30,base,experts=load()
    plan=dict(specs=SPECS,cap=CAP,l2=REG,sacrificed_training_risk_cap=1.05,
        primary_protected='protected_consensus',primary_tradeoff='magnitude_compact',
        high_membership='50% prefix-only same-clock empirical probability, shrunk by two global pseudo-observations; 50% predicted-level membership',
        training='mature complete disjoint blocks; five excluded destination cell groups; worst targeted metric across days',
        outer=list(OUTER),historical_data_previously_exposed=True,official_scores_used_for_fit=False,submission=False)
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    results={};rows=[];folds=[]
    for method,spec in SPECS.items():
        folder=OUT/method;folder.mkdir(exist_ok=True);ps={}
        for o in ALL:
            ps[o],rec=gate(y,o,base,experts,method)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',rec)
            print('COMPLETE',method,o,flush=True)
        a=evaluate(y,ps,base);b=evaluate(y,ps,r30)
        target_wins=int((np.array(a['fold_gains'])[:,spec['targets']]>1e-8).all(1).sum())
        results[method]=dict(vs_R36=a,vs_R30=b,target_wins=target_wins)
        rows.append(dict(method=method,targets=','.join(METRICS[i] for i in spec['targets']),
            **a['pooled_metrics'],**{f'gain_{k}_pct':v for k,v in a['pooled_gains'].items()},target_win_windows=target_wins))
        for i,o in enumerate(OUTER):folds.append(dict(method=method,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'gain_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
        frame=template.copy();frame.iloc[:,1:]=ps[1728]
        frame.to_csv(OUT/f'cell30_R38_{method}_RESEARCH.csv',index=False,float_format='%.10f')
        write(OUT/'results.json',dict(results=results,source_sha256=sha(__file__),submission=False))
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
