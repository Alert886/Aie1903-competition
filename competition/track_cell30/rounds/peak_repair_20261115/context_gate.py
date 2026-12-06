"""Permit different sign shrinkage using forecast-time state, not target cohorts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize


def context(o,bank,y,kind):
    b=bank[f'latest_{o}'];flow=expit(np.log(np.maximum(b,1)/1e6)/.35)
    base=np.stack([1-flow,flow],-1)
    if kind=='flow':return base
    ix,ch=resolved(o)
    if ix:
        old=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);target=y[np.array(ix)-290]
        # Only already issued and resolved forecast errors, with a one-day prior.
        ratio=np.sum(target-old,axis=0)/np.maximum(old.sum(0),1)
        ratio*=len(ix)/(len(ix)+288)
    else:ratio=np.zeros(30)
    under=expit(ratio/.10)
    result=np.concatenate([base*(1-under)[None,:,None],base*under[None,:,None]],-1)
    assert np.allclose(result.sum(-1),1)
    return result


def make_d(o,bank,y,kind):
    b=bank[f'latest_{o}'];delta=middle(o,bank,y)-b;g=context(o,bank,y,kind)
    return np.concatenate([np.maximum(delta,0)[...,None]*g,np.minimum(delta,0)[...,None]*g],-1)


def fit(o,bank,y,ds):
    ix,ch=resolved(o);idx=np.array(ix);Y=y[idx-290].ravel();B=np.stack([bank[f'latest_{s}'][h] for s,h in ch]).ravel()
    d=np.stack([ds[s][h] for s,h in ch]);k=d.shape[-1];D=d.reshape(-1,k);n=len(Y);ref=score(Y,B)
    a=np.zeros((4,n));a[0]=1/n
    for j,m in enumerate([Y>0,Y>=3e5,Y>=1e6],1):a[j,m]=100/(m.sum()*Y[m])
    def ev(w):
        e=B+D@w-Y;ab=a@abs(e);rm=np.sqrt(np.mean(e*e));ls=np.r_[ab[0],rm,ab[1:]];ja=(a*np.sign(e))@D;jr=e@D/(n*rm)
        return 1-ls/ref,-np.vstack([ja[0],jr,ja[1:]])/ref[:,None]
    old,_=ev(np.ones(k));floor=np.maximum(old,0);floor[1]=0
    def con(x):
        gains,jac=ev(x[:-1]);return np.r_[gains-x[-1],gains-floor],np.vstack([np.column_stack([jac,-np.ones(5)]),np.column_stack([jac,np.zeros(5)])])
    def fun(x):return -x[-1]+.0001*np.mean((x[:-1]-1)**2),np.r_[.0002*(x[:-1]-1)/k,-1]
    res=minimize(fun,np.r_[np.ones(k),min(old.min(),0)],jac=True,method='SLSQP',bounds=[(0,2)]*k+[(-.1,.1)],constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':300,'ftol':1e-11})
    success=bool(res.success and np.isfinite(res.x).all() and con(res.x)[0].min()>=-1e-8)
    w=res.x[:-1] if success else np.zeros(k)
    return w,{'success':success,'message':str(res.message),'weights':w.tolist(),'old_fit_gain_pct':(100*old).tolist(),'fit_gain_pct':(100*ev(w)[0]).tolist(),'max_training_target':max(ix),'min_training_target':min(ix)}


def main():
    plan={'arms':['flow','past_bias_flow'],'parameters':[4,8],
          'reason':'Global sign coefficients cannot preserve the four historical gains while repairing RMSE; test a small conditional extension, not per-Cell overrides chosen on held-out errors.',
          'flow_gate':'expit(log(parent/1m)/.35)',
          'past_bias_gate':'expit(cell past relative mean error * n/(n+288) / .10); computed independently at each source origin',
          'bounds':'Each sign multiplier in [0,2]; convex gates sum1; corrections bounded by10% of parent',
          'fit':'maximin five gains, preserve the four old middle gains on prior resolved targets; fixed .0001 mean-square pull to1',
          'failure':'failed constrained fit returns parent and is not called preserved gain',
          'selection':'One control and one contextual extension; no outer-window parameter sweep'}
    (P/'context_gate_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));preds={};fits={}
    for kind in plan['arms']:
        ds={o:make_d(o,bank,y[:o-290],kind) for o in OS}
        for o in EVAL+[1728]:
            w,info=fit(o,bank,y[:o-290],ds);fits[f'{kind}_{o}']=info;preds[f'{kind}_{o}']=bank[f'latest_{o}']+ds[o]@w
            print(kind,o,info['success'],info['fit_gain_pct'],flush=True)
    out={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,plan['arms'])}
    np.savez_compressed(P/'context_gate_predictions.npz',**preds);(P/'context_gate_results.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':main()
