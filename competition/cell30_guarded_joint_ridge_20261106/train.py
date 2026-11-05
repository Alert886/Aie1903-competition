"""Refit the selected temporal calibration on a verified frozen feature bundle.

This trains the new calibration layer, not the seven upstream foundations.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from fusion import H,ORIGINS,read,verify_manifest

def objective(y,b,x,w):
    y,b=y.ravel()/1e6,b.ravel()/1e6
    x=x.reshape(-1,27);w=w.ravel();w=w/w.sum()
    masks=[y>0,y>=.3,y>=1]
    norms=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),
       *[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    def risks(theta):
        z=np.tanh(x@theta);p=b*(1+.02*z);e=p-y
        ae=np.sqrt(e*e+1e-12);rmse=np.sqrt(np.sum(w*e*e)+1e-12);dp=b*.02*(1-z*z)
        values=[np.sum(w*ae),rmse];derivatives=[w*e/ae,w*e/rmse]
        for mask in masks:
            weights=np.zeros_like(w);weights[mask]=w[mask]/(w[mask].sum()*y[mask])
            values.append(np.sum(weights*ae));derivatives.append(weights*e/ae)
        return np.array(values)/norms,np.stack([(de*dp)@x/n for de,n in zip(derivatives,norms)])
    def loss(v):
        return float(v[-1]+.002*np.dot(v[:-1],v[:-1])),np.r_[.004*v[:-1],1.]
    return risks,loss

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--origin',type=int,choices=ORIGINS,default=1728)
    args=parser.parse_args();verify_manifest(args.bundle)
    origin=args.origin;prior=[s for s in ORIGINS if s+H<=origin]
    theta=np.zeros(27);info=dict(cold=True)
    if prior:
        y=pd.read_csv(args.bundle/'data/train.csv').iloc[:,1:].to_numpy(float)
        truth=np.concatenate([y[s:s+H] for s in prior])
        b=np.concatenate([np.load(args.bundle/f'origins/{s}/anchor.npy') for s in prior])
        x=np.concatenate([np.load(args.bundle/f'origins/{s}/temporal_features.npy') for s in prior])
        indices=np.concatenate([np.arange(s,s+H) for s in prior]);assert indices.max()<origin
        ids,counts=np.unique(indices,return_counts=True);multiplicity=dict(zip(ids.tolist(),counts.tolist()))
        weights=np.array([np.exp(-(origin-1-t)/576)/multiplicity[int(t)] for t in indices])
        w=np.broadcast_to(weights[:,None],truth.shape).copy()
        risks,loss=objective(truth,b,x,w)
        fit=minimize(loss,np.r_[theta,1.0000001],jac=True,method='SLSQP',
            bounds=[(-2,2)]*27+[(.5,1.1)],constraints=[dict(type='ineq',fun=lambda v:v[-1]-risks(v[:-1])[0],
              jac=lambda v:np.c_[-risks(v[:-1])[1],np.ones(5)])],options=dict(maxiter=180,ftol=1e-10))
        candidate=fit.x[:-1]
        feasible=bool(np.min(fit.x[-1]-risks(candidate)[0])>=-1e-6 and max(risks(candidate)[0])<=1.000001)
        if feasible:theta=candidate
        info=dict(cold=False,success=bool(fit.success),message=str(fit.message),fallback=not feasible,training_risk_ratios=risks(theta)[0].tolist())
    out=dict(origin=origin,prior=prior,last_training_label=max(prior)+288 if prior else None,theta=theta.tolist(),cap=.02,**info)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    reference=np.array(read(args.bundle/f'origins/{origin}/temporal_parameters.json')['theta'])
    print(json.dumps(dict(output=str(args.output),coefficient_max_difference=float(np.max(abs(reference-theta))),**info)))

if __name__=='__main__':main()
