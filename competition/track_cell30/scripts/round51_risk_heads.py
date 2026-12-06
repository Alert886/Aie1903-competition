"""Causal multi-risk stacking of distinct shallow-tree heads; no outer score selection."""
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT, METRICS, metrics, read, write, sha
from round48_plan import ORIGINS, OUTER, H, mature, OUT as R48
from round49_constrained import risk_and_gradient
from round50_state_trees import OUT as R50, KINDS

OUT=ROOT.parent/'round51_cell30_risk_heads_20261104'


def register():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(hypothesis='A single loss or a discrete head choice cannot balance conditional tail and relative risks. Learn continuous, smooth-flow combinations of distinct causal mean/median/joint tree residuals.',
        origins=list(ORIGINS),outer=list(OUTER),heads=list(KINDS),primary='risk_stack',
        input_hashes={f'{o}/{k}':sha(R50/f'predictions/{o}/{k}.npy') for o in ORIGINS for k in KINDS},
        reference_hashes={str(o):sha(R48/f'predictions/{o}/R45_style_causal_rebuild.npy') for o in ORIGINS},
        coefficients='9 shared nonnegative coefficients: 3 heads x 3 smooth predicted-flow partitions; sum<=2 per partition',
        regularization=.01,objective='equal five relative errors; hard no-regression constraints for all five risks on every complete training block',
        training='exclude destination cell group; head forecasts must have been generated before their labels; only completed disjoint windows with a trained head are eligible',
        cold_start='unchanged R50 joint head when no completed trained-head forecast exists',
        fixed_before_scores=True,no_outer_hyperparameter_search=True,all_history_previously_exposed=True,
        reference_is_causal_rebuild=True,weekend_validation=False,automatic_submission=False))
    print('REGISTERED',OUT)


def basis(b,heads):
    a=b/(b+3e5);c=b/(b+1e6);g=np.stack([1-a,a-c,c],-1)
    return (g[...,None]*(heads-b[...,None])[...,None,:]/1e6).reshape(*b.shape,9)


def fit_weights(blocks):
    zero=np.zeros(9);scales=[risk_and_gradient(y,b,d,zero)[0].clip(1e-12) for y,b,d in blocks]
    def values(w):
        results=[risk_and_gradient(y,b,d,w) for y,b,d in blocks]
        return np.stack([v/s for (v,j),s in zip(results,scales)]),np.stack([j/s[:,None] for (v,j),s in zip(results,scales)])
    sums=np.kron(np.eye(3),np.ones((1,3)))
    def objective(w):
        v,j=values(w);return v.mean()+.01*np.dot(w,w),j.mean((0,1))+.02*w
    def cons(w):return np.r_[2-sums@w,1-values(w)[0].ravel()]
    def jac(w):return np.concatenate([-sums,-values(w)[1].reshape(-1,9)])
    sol=minimize(objective,zero,jac=True,method='SLSQP',bounds=[(0,2)]*9,
        constraints=[dict(type='ineq',fun=cons,jac=jac)],options=dict(maxiter=200,ftol=1e-10))
    valid=bool(sol.success and np.isfinite(sol.x).all() and cons(sol.x).min()>=-1e-7)
    w=sol.x if valid else zero
    return w,dict(accepted=valid,solver_success=bool(sol.success),message=str(sol.message),constraint_min=float(cons(w).min()),training_ratios=values(w)[0].tolist())


def fit():
    assert not (OUT/'frozen.json').exists()
    plan=read(OUT/'plan.json');base={};ds={};records=[];hashes={}
    for o in ORIGINS:
        path=R48/f'predictions/{o}/R45_style_causal_rebuild.npy';assert sha(path)==plan['reference_hashes'][str(o)];b=np.load(path);base[o]=b
        heads=[]
        for k in KINDS:
            path=R50/f'predictions/{o}/{k}.npy';assert sha(path)==plan['input_hashes'][f'{o}/{k}'];heads.append(np.load(path))
        ds[o]=basis(b,np.stack(heads,-1));prior=[s for s in mature(o) if mature(s)]
        y=pd.read_csv(R48/f'prefix_{o}.csv').iloc[:,1:].to_numpy(float);assert y.shape==(o,30)
        p=b.copy() if prior else heads[0].copy();groups=[]
        for group in range(5) if prior else []:
            dest=np.arange(30)%5==group;tr=~dest
            blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,ds[s][:,tr].reshape(-1,9)) for s in prior]
            weights,info=fit_weights(blocks);p[:,dest]+=1e6*(ds[o][:,dest]@weights)
            groups.append(dict(excluded_cells=np.flatnonzero(dest).tolist(),weights=weights.tolist(),**info))
        assert np.isfinite(p).all() and (p>=0).all()
        assert np.max(abs(p-b)/np.maximum(b,1.))<=.30000001
        folder=OUT/f'predictions/{o}';folder.mkdir(parents=True,exist_ok=True);np.save(folder/'risk_stack.npy',p)
        rec=dict(origin=o,training_origins=prior,last_label=max(prior)+H-1 if prior else None,cold_start=not prior,groups=groups)
        write(folder/'fit.json',rec);records.append(rec);hashes[str(o)]=sha(folder/'risk_stack.npy')
        print('FROZEN',o,prior,flush=True)
    write(OUT/'frozen.json',dict(records=records,prediction_hashes=hashes,outer_scored=False))


def score():
    assert not (OUT/'evaluation.json').exists()
    frozen=read(OUT/'frozen.json');y=pd.read_csv(ROOT/'data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    rows=[];blocks=[];bs=[];ps=[];counts=[]
    for o in OUTER:
        path=OUT/f'predictions/{o}/risk_stack.npy';assert sha(path)==frozen['prediction_hashes'][str(o)]
        p=np.load(path);b=np.load(R48/f'predictions/{o}/R45_style_causal_rebuild.npy');ps.append(p);bs.append(b)
        sv=metrics(y[o:o+H],p);bv=metrics(y[o:o+H],b);counts.append(int((sv<bv).sum()))
        for name,v in [('reference',bv),('risk_stack',sv)]:blocks.append(dict(model=name,origin=o,**dict(zip(METRICS,v))))
    truth=np.concatenate([y[o:o+H] for o in OUTER]);v=metrics(truth,np.concatenate(ps));b=metrics(truth,np.concatenate(bs))
    for name,s in [('reference',b),('risk_stack',v)]:rows.append(dict(model=name,**dict(zip(METRICS,s))))
    accept=bool((v<b).sum()>=4 and sum(c>=4 for c in counts)>=2 and max(v/b)<=1.02)
    primary=dict(model='risk_stack',mean_ratio=float((v/b).mean()),improved_metrics=int((v<b).sum()),blocks=counts,
        qualifies=accept,reaches_target=bool(accept and (v/b).mean()<=.99))
    write(OUT/'evaluation.json',dict(pooled=rows,primary=primary,automatic_submission=False))
    pd.DataFrame(rows).to_csv(OUT/'pooled_metrics.csv',index=False);pd.DataFrame(blocks).to_csv(OUT/'fold_metrics.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False));print(primary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','fit','score']);a=p.parse_args();{'plan':register,'fit':fit,'score':score}[a.stage]()
