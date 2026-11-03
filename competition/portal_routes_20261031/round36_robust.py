"""Low-dimensional, per-day constrained expert gates; all targets are mature."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,metrics,evaluate,mature_origins,assert_separate,write,read,sha
from round35_dynamic import load

OUT=ROOT.parent/'round36_cell30_robust_20261103'
METHODS=['global_safe','flow_safe','flow_worst_day']
CAP=.20
REG=.003
EXPERTS=['timesfm_raw','timesfm_log','chronos_log','toto','pure_lstm_3seeds',
         'timestral_raw_uni_clock_median','timestral_raw_uni_clock_integral',
         't0gamma_log_joint_clock_median','t0gamma_raw_uni_clock_median','t0gamma_raw_uni_clock_integral',
         'early_rebuilt','R34_forward']


def inputs():
    early,base,ex,names=load();chosen=[names.index(n) for n in EXPERTS[:-1]]
    experts={o:np.concatenate([ex[o][...,chosen],np.load(ROOT.parent/f'round34_cell30_experts_20261103/forward_selected/prediction_{o}.npy')[...,None]],-1) for o in ALL}
    return early,base,experts


def basis(base,expert,method):
    # Smooth partitions use only predicted values, not the unknown future flow.
    if method=='global_safe':g=np.ones((*base.shape,1))
    else:
        a=base/(base+3e5);b=base/(base+1e6)
        g=np.stack([1-a,a-b,b],axis=-1)
    assert (g>=0).all();np.testing.assert_allclose(g.sum(-1),1)
    delta=np.clip(expert-base[...,None],-CAP*base[...,None],CAP*base[...,None])/1e6
    return (g[...,None]*delta[...,None,:]).reshape(*base.shape,-1)


def risks(y,b,d,w):
    e=b+d@w-y;ae=abs(e);n=len(y);m=y>0
    rmse=np.sqrt(np.mean(e*e)+1e-24)
    v=np.array([ae.mean(),rmse,np.mean(ae[m]/y[m])])
    grad=np.stack([np.sign(e)@d/n,(e@d)/(n*rmse),(np.sign(e[m])/y[m])@d[m]/m.sum()])
    return v,grad


def fit(blocks,method,k,criterion='balanced'):
    dim=blocks[0][2].shape[-1];groups=dim//k
    scales=[risks(y,b,d,np.zeros(dim))[0].clip(1e-12) for y,b,d in blocks]
    def values(w):
        rs=[];js=[]
        for (y,b,d),s in zip(blocks,scales):
            v,j=risks(y,b,d,w);rs.append(v/s);js.append(j/s[:,None])
        return np.stack(rs),np.stack(js)
    worst=method=='flow_worst_day'
    def objective(z):
        w=z[:dim];v,j=values(w)
        penalty=REG*np.sum(w*w);grad=2*REG*w
        if worst:return z[-1]+penalty,np.r_[grad,1.]
        if criterion=='mape':return v[:,2].mean()+penalty,j[:,2].mean(axis=0)+grad
        return v.mean()+penalty,j.mean(axis=(0,1))+grad
    def constraints(z):
        v,j=values(z[:dim]);w=z[:dim]
        parts=[1-w.reshape(groups,k).sum(1),1-v.ravel()]
        if worst:parts.append(z[-1]-v.ravel())
        return np.concatenate(parts)
    def jac(z):
        v,j=values(z[:dim]);sums=np.zeros((groups,dim))
        for i in range(groups):sums[i,i*k:(i+1)*k]=-1
        rows=np.concatenate([sums,-j.reshape(-1,dim)])
        if worst:rows=np.concatenate([np.c_[rows,np.zeros(len(rows))],np.c_[-j.reshape(-1,dim),np.ones(v.size)]])
        return rows
    start=np.zeros(dim+int(worst))
    if worst:start[-1]=1
    sol=minimize(objective,start,jac=True,method='SLSQP',bounds=[(0,1)]*dim+([(0,1)] if worst else []),
                 constraints=[dict(type='ineq',fun=constraints,jac=jac)],
                 options={'maxiter':150,'ftol':1e-9})
    vals,_=values(sol.x[:dim]);feasible=bool(np.min(constraints(sol.x))>=-1e-7)
    accepted=bool(sol.success and feasible and np.isfinite(sol.x).all())
    weights=sol.x[:dim] if accepted else np.zeros(dim)
    return dict(weights=weights.tolist(),accepted=accepted,solver_success=bool(sol.success),
                solver_message=str(sol.message),iterations=int(sol.nit),training_ratios=vals.tolist(),
                constraint_min=float(np.min(constraints(sol.x))))


def gate(y,o,base,experts,method):
    mature=mature_origins(o);assert_separate(mature,[o])
    if not mature:return base[o].copy(),dict(origin=o,training_origins=[],groups=[])
    bs={s:basis(base[s],experts[s],method) for s in mature+[o]}
    pred=base[o].copy();groups=[]
    for fold in range(5):
        val=np.arange(30)%5==fold;tr=~val
        blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,
                 bs[s][:,tr].reshape(-1,bs[s].shape[-1])) for s in mature]
        model=fit(blocks,method,experts[o].shape[-1])
        pred[:,val]+=1e6*(bs[o][:,val]@np.array(model['weights']))
        groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=model))
    assert np.isfinite(pred).all() and (pred>=0).all()
    assert np.max(abs(pred-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-7
    return pred,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=groups)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();early,base,experts=inputs()
    plan=dict(methods=METHODS,experts=EXPERTS,cap=CAP,l2=REG,
              primary='flow_worst_day',train='mature nonoverlapping label blocks; five excluded destination cell groups',
              constraints='MAE/RMSE/MAPE <= R30 on every training day; nonnegative weights, sum<=1 in each soft flow band',
              features='predicted flow only; knots 300000 and 1000000; no true future flow',
              outcome='primary model fixed before scoring; no automatic submission or historical winner selection',
              outer=list(OUTER),all_history_previously_exposed=True,
              limitations='frozen experts inherit previous historical model selection; only gate uses repaired causal protocol')
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    results={};rows=[];folds=[]
    for method in METHODS:
        folder=OUT/method;folder.mkdir(exist_ok=True);ps={}
        for o in ALL:
            ps[o],rec=gate(y,o,base,experts,method)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',rec)
            print('COMPLETE',method,o,flush=True)
        a=evaluate(y,ps,base);b=evaluate(y,ps,early)
        results[method]=dict(vs_R30=a,vs_early=b)
        rows.append(dict(method=method,**a['pooled_metrics'],**{f'gain_{k}_pct':v for k,v in a['pooled_gains'].items()},
                         dual_wins=a['both_metric_fold_wins']))
        for i,o in enumerate(OUTER):folds.append(dict(method=method,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'gain_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
        frame=template.copy();frame.iloc[:,1:]=ps[1728]
        frame.to_csv(OUT/f'cell30_R36_{method}_RESEARCH.csv',index=False,float_format='%.10f')
        # Save progress only after a complete method, so interrupted runs remain inspectable.
        write(OUT/'results.json',dict(results=results,source_sha256=sha(__file__),submission=False))
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
        pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
