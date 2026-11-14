"""Convex peak-level bias calibration with one-day-equivalent shrinkage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,middle,summarize
ARMS=['global_bias','cell_bias']


def fit(o,bank,y,anchors,kind):
    ix,ch=resolved(o);idx=np.array(ix);Y=y[idx-290];B=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);A=np.stack([anchors[s][h] for s,h in ch]);n=Y.size
    scale=B*(B/(B+3e6))**2
    ref=score(Y,B);old=score(Y,A);cols=np.array([0,2,3,4]);limits=np.minimum(ref[cols],old[cols])
    weights=np.zeros((4,*Y.shape));weights[0]=1/n
    for j,mask in enumerate([Y>0,Y>=3e5,Y>=1e6],1):weights[j][mask]=100/(mask.sum()*Y[mask])
    reg=288*np.mean(scale*scale,axis=0)/n
    k=1 if kind=='global_bias' else 30
    def ev(w):
        e=A+scale*w-Y;ae=(weights*abs(e)[None]).sum((1,2));jac=(weights*np.sign(e)[None]*scale[None]).sum(1)
        mse=np.mean(e*e);dmse=2*np.sum(e*scale,axis=0)/n
        if k==1:jac=jac.sum(1,keepdims=True);dmse=np.array([dmse.sum()])
        return ae,jac,mse,dmse
    regcoeff=np.array([reg.sum()]) if k==1 else reg
    def obj(w):
        _,_,mse,g=ev(w);return (mse+np.sum(regcoeff*w*w))/(ref[1]**2),(g+2*regcoeff*w)/(ref[1]**2)
    def con(w):
        loss,jac,mse,dmse=ev(w);return np.r_[(limits-loss)/ref[cols],1-mse/ref[1]**2],np.vstack([-jac/ref[cols,None],-dmse[None]/ref[1]**2])
    res=minimize(obj,np.zeros(k),jac=True,method='SLSQP',bounds=[(-.05,.05)]*k,constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':250,'ftol':1e-11})
    ok=bool(res.success and np.isfinite(res.x).all() and con(res.x)[0].min()>=-1e-8)
    w=res.x if ok else np.zeros(k)
    fitgain=100*(1-score(Y,A+scale*w)/ref)
    return w,{'success':ok,'message':str(res.message),'weights':w.tolist(),'training_gain_pct':fitgain.tolist(),'minimum_constraint':float(con(res.x)[0].min()),'max_training_target':int(idx.max()),'prior_equivalent_rows':288}


def main():
    plan={'arms':ARMS,'parameters':[1,30],'inference_delta':'theta_cell * parent * (parent/(parent+3m))^2',
          'bounds':'theta in [-.05,.05]; forecast correction <=5% parent, no target-cohort routing',
          'ridge_prior':'288 zero-bias pseudo-observations per Cell, weighted by that Cell historical squared feature scale; same prior for every Cell',
          'objective':'convex normalized MSE + ridge; four observed prior losses <= min(parent,middle), RMSE<=parent',
          'reason':'Signed expert correction improved the four held-out losses but again failed RMSE; isolate persistent conditional level bias with a strongly shrunk convex model instead of a high-capacity network.',
          'selection':'All 30 Cells treated symmetrically; no problematic Cell/time chosen from diagnostic labels; one global control and one per-Cell model, no strength sweep'}
    (P/'shrunk_cell_bias_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));anchors={o:middle(o,bank,y[:o-290]) for o in OS};fits={};preds={}
    for arm in ARMS:
        for o in EVAL+[1728]:
            w,info=fit(o,bank,y[:o-290],anchors,arm);fits[f'{arm}_{o}']=info;b=bank[f'latest_{o}'];preds[f'{arm}_{o}']=anchors[o]+b*(b/(b+3e6))**2*w
            print(arm,o,info['success'],info['training_gain_pct'],flush=True)
    result={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'shrunk_cell_bias_predictions.npz',**preds);(P/'shrunk_cell_bias_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
