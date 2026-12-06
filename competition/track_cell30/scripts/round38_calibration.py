"""Five-coefficient shape calibration, six explicit triples including high masked risk."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,evaluate,mature_origins,assert_separate,read,write,sha
from round37_protect import load,risks

OUT=ROOT.parent/'round38b_cell30_calibration_20261103'
KNOTS=np.array([1e5,3e5,1e6,3e6,1e7])
CAP=.15
REG=.001
SPECS={'mae_rmse_high':[0,1,4],'mae_mape_high':[0,2,4],'mae_masked_pair':[0,3,4],
       'rmse_mape_high':[1,2,4],'rmse_masked_pair':[1,3,4],'relative_three':[2,3,4]}


def basis(b):
    # Linear interpolation on log predicted flow; constant coefficients outside knots.
    x=np.log(np.maximum(b,1));k=np.log(KNOTS)
    weights=np.stack([np.interp(x,k,np.eye(len(k))[j]) for j in range(len(k))],axis=-1)
    np.testing.assert_allclose(weights.sum(-1),1)
    return CAP*b[...,None]*weights/1e6


def fit(blocks,targets):
    scales=[risks(y,b,d,np.zeros(5))[0].clip(1e-12) for y,b,d in blocks]
    caps=np.full(5,1.05);caps[targets]=1.
    def calc(w):
        v=[];j=[]
        for (yy,bb,dd),s in zip(blocks,scales):
            a,g=risks(yy,bb,dd,w);v.append(a/s);j.append(g/s[:,None])
        return np.stack(v),np.stack(j)
    diff=np.diff(np.eye(5),axis=0)
    def objective(z):
        w=z[:-1];penalty=REG*(w@w+np.sum((diff@w)**2))
        return z[-1]+penalty,np.r_[2*REG*(w+diff.T@diff@w),1.]
    def constraint(z):
        v,j=calc(z[:-1]);return np.r_[(caps-v).ravel(),(z[-1]-v[:,targets]).ravel()]
    def jac(z):
        v,j=calc(z[:-1]);t=j[:,targets].reshape(-1,5)
        return np.concatenate([np.c_[-j.reshape(-1,5),np.zeros(v.size)],np.c_[-t,np.ones(len(t))]])
    sol=minimize(objective,np.r_[np.zeros(5),1.],jac=True,method='SLSQP',bounds=[(-1,1)]*5+[(0,1)],
        constraints=[dict(type='ineq',fun=constraint,jac=jac)],options={'maxiter':200,'ftol':1e-9})
    ok=bool(sol.success and np.isfinite(sol.x).all() and min(constraint(sol.x))>=-1e-7)
    return dict(weights=(sol.x[:-1] if ok else np.zeros(5)).tolist(),accepted=ok,solver_success=bool(sol.success),
        message=str(sol.message),iterations=int(sol.nit),training_ratios=calc(sol.x[:-1])[0].tolist(),
        caps=caps.tolist(),constraint_min=float(min(constraint(sol.x))))


def gate(y,o,base,method):
    mature=mature_origins(o);assert_separate(mature,[o]);p=base[o].copy()
    if not mature:return p,dict(origin=o,training_origins=[],groups=[])
    ds={s:basis(base[s]) for s in mature+[o]};groups=[]
    for group in range(5):
        val=np.arange(30)%5==group;tr=~val
        blocks=[(y[s:s+H,tr].ravel()/1e6,base[s][:,tr].ravel()/1e6,ds[s][:,tr].reshape(-1,5)) for s in mature]
        m=fit(blocks,SPECS[method]);p[:,val]+=1e6*(ds[o][:,val]@np.array(m['weights']))
        groups.append(dict(excluded_cells=np.flatnonzero(val).tolist(),model=m))
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.max(abs(p-base[o])/np.maximum(base[o],1e-8))<=CAP+1e-7
    return p,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=groups)


def main():
    OUT.mkdir(exist_ok=True);y,_,template=data();r30,b,_=load()
    plan=dict(specs=SPECS,knots=KNOTS.tolist(),cap=CAP,l2_and_smoothness=REG,
        primary='mae_masked_pair',target_training_day_caps=1.,sacrificed_training_day_caps=1.05,
        objective='worst targeted risk over mature days; 5 global coefficients per excluded destination cell group',
        outer=list(OUTER),previously_seen_history=True,registered_after='R38 diagnostics',
        official_scores_used_in_fit=False,submission=False)
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')==plan
    else:write(OUT/'plan.json',plan)
    rows=[];folds=[];results={}
    for method,targets in SPECS.items():
        folder=OUT/method;folder.mkdir(exist_ok=True);ps={}
        for o in ALL:
            ps[o],record=gate(y,o,b,method)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',record)
            print('COMPLETE',method,o,flush=True)
        a=evaluate(y,ps,b);bb=evaluate(y,ps,r30)
        wins=int((np.array(a['fold_gains'])[:,targets]>1e-8).all(1).sum())
        results[method]=dict(vs_R36=a,vs_R30=bb,target_wins=wins)
        rows.append(dict(method=method,targets=','.join(METRICS[i] for i in targets),**a['pooled_metrics'],
            **{f'gain_{k}_pct':v for k,v in a['pooled_gains'].items()},target_win_windows=wins))
        for i,o in enumerate(OUTER):folds.append(dict(method=method,origin=o,**dict(zip(METRICS,a['scores'][i])),
            **{f'gain_{k}_pct':v for k,v in zip(METRICS,a['fold_gains'][i])}))
        frame=template.copy();frame.iloc[:,1:]=ps[1728]
        frame.to_csv(OUT/f'cell30_R38B_{method}_RESEARCH.csv',index=False,float_format='%.10f')
        write(OUT/'results.json',dict(results=results,source_sha256=sha(__file__),submission=False))
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_fold.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
