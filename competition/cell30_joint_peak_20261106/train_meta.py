"""Refit the selected18-parameter meta layer from saved causal teachers."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from model import ORIGINS,H,teachers,read,verify_bundles

def problem(y,b,x,w):
    y,b=y.ravel()/1e6,b.ravel()/1e6;x=x.reshape(-1,18)/1e6;w=w.ravel();w=w/w.sum()
    masks=[y>0,y>=.3,y>=1]
    norms=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),
       *[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    def risks(theta):
        e=b+x@theta-y;ae=np.sqrt(e*e+1e-12);rmse=np.sqrt(np.sum(w*e*e)+1e-12)
        values=[np.sum(w*ae),rmse];derivative=[w*e/ae,w*e/rmse]
        for m in masks:
            weights=np.zeros_like(w);weights[m]=w[m]/(w[m].sum()*y[m]);values.append(np.sum(weights*ae));derivative.append(weights*e/ae)
        return np.array(values)/norms,np.stack([d@x/n for d,n in zip(derivative,norms)])
    def objective(theta):
        values,jac=risks(theta)
        return float(values.mean()+1e-4*np.dot(theta,theta)),jac.mean(0)+2e-4*theta
    return risks,objective

def main():
    p=argparse.ArgumentParser();p.add_argument('--upgrade',type=Path,required=True);p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--origin',type=int,choices=ORIGINS,default=1728);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();verify_bundles(args.upgrade,args.previous)
    y=pd.read_csv(args.previous/'data/train.csv').iloc[:,1:].to_numpy(float)
    origin=args.origin;prior=[s for s in ORIGINS if s+H<=origin];theta=np.zeros(18);info=dict(cold=True)
    if prior:
        components=[teachers(args.upgrade,args.previous,s,y) for s in prior]
        b=np.concatenate([item[0] for item in components]);x=np.concatenate([item[1] for item in components]);truth=np.concatenate([y[s:s+H] for s in prior])
        indices=np.concatenate([np.arange(s,s+H) for s in prior]);assert indices.max()<origin
        unique,count=np.unique(indices,return_counts=True);multiplicity=dict(zip(unique.tolist(),count.tolist()))
        weight=np.array([np.exp(-(origin-1-t)/576)/multiplicity[int(t)] for t in indices]);w=np.broadcast_to(weight[:,None],truth.shape).copy()
        risks,loss=problem(truth,b,x,w)
        fit=minimize(loss,theta,jac=True,method='SLSQP',bounds=[(0,1)]*18,
            constraints=[dict(type='ineq',fun=lambda t:1.0000001-risks(t)[0],jac=lambda t:-risks(t)[1])],options=dict(maxiter=250,ftol=1e-12))
        fallback=max(risks(fit.x)[0])>1.000001
        if not fallback:theta=fit.x
        info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risks(theta)[0].tolist())
    result=dict(origin=origin,prior=prior,max_training_label=max(prior)+288 if prior else None,theta=theta.tolist(),**info)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_bytes((json.dumps(result,indent=2)+'\n').encode())
    previous=np.array(read(args.upgrade/f'origins/{origin}/meta_parameters.json')['theta'])
    print(json.dumps(dict(output=str(args.output),coefficient_max_difference=float(np.max(abs(previous-theta))),**info)))
if __name__=='__main__':main()
