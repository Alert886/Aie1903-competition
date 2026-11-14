"""Small signed disagreement correction, minimizing MSE under four hard guards."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from asymmetric import P,OLD,OS,H,EVAL,resolved,score,masses,middle,summarize
from tail_mean import tail_excess
ARMS=['signed_all','signed_peak']


def directions(o,bank,y,r65,kind):
    b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}'];m,_=masses(o,bank,y,'group');mu=(m*q).sum(0)
    tail,_=tail_excess(o,bank,y)
    alternatives=[r65[o],bank[f'learned_{o}'],mu,q[10],mu+tail]
    d=np.stack([np.clip(a-b,-.2*b,.2*b) for a in alternatives],-1)
    if kind=='signed_peak':
        # Independent forecast disagreement can indicate peaks missed by one model.
        upper=np.maximum.reduce([q[18],r65[o],bank[f'learned_{o}']])
        gate=expit(np.log(np.maximum(upper,1)/3e6)/.35)
        d*=gate[...,None]
    return d


def fit(o,bank,y,ds,anchors):
    ix,ch=resolved(o);ix=np.array(ix);Y=y[ix-290].ravel();B=np.stack([bank[f'latest_{s}'][h] for s,h in ch]).ravel();A=np.stack([anchors[s][h] for s,h in ch]).ravel()
    DD=np.stack([ds[s][h] for s,h in ch]);k=DD.shape[-1];D=DD.reshape(-1,k);n=len(Y);ref=score(Y,B);old=score(Y,A)
    # Four absolute-error objectives as linear weighted sums, RMSE separate.
    weights=np.zeros((4,n));weights[0]=1/n
    for j,m in enumerate([Y>0,Y>=3e5,Y>=1e6],1):weights[j,m]=100/(m.sum()*Y[m])
    cols=np.array([0,2,3,4]);limits=np.minimum(ref[cols],old[cols])
    def evaluate(w):
        e=A+D@w-Y;loss=weights@abs(e);jac=(weights*np.sign(e))@D;mse=np.mean(e*e);dmse=2*e@D/n
        return loss,jac,mse,dmse
    # Signed coefficients represented as positive-negative pairs for a linear L1 bound.
    def unpack(x):return x[:k]-x[k:]
    def objective(x):
        w=unpack(x);_,_,mse,g=evaluate(w);val=mse/(ref[1]**2)+.001*(w@w);jac=g/(ref[1]**2)+.002*w
        return val,np.r_[jac,-jac]
    def constraints(x):
        w=unpack(x);loss,jac,mse,dmse=evaluate(w)
        c=np.r_[(limits-loss)/ref[cols],1-mse/(ref[1]**2),.5-x.sum()]
        j=np.vstack([-jac/ref[cols,None],-dmse[None]/(ref[1]**2)]);j=np.column_stack([j,-j]);j=np.vstack([j,-np.ones(2*k)])
        return c,j
    res=minimize(objective,np.zeros(2*k),jac=True,method='SLSQP',bounds=[(0,.25)]*(2*k),constraints=[{'type':'ineq','fun':lambda x:constraints(x)[0],'jac':lambda x:constraints(x)[1]}],options={'maxiter':350,'ftol':1e-11})
    ok=bool(res.success and np.isfinite(res.x).all() and constraints(res.x)[0].min()>=-1e-8)
    w=unpack(res.x) if ok else np.zeros(k)
    candidate=A+D@w;gains=100*(1-score(Y,candidate)/ref)
    return w,{'success':ok,'message':str(res.message),'weights':w.tolist(),'training_gain_pct':gains.tolist(),'minimum_constraint':float(constraints(res.x)[0].min()),'max_training_target':int(ix.max()),'min_training_target':int(ix.min()),'fallback':'unchanged middle, still unqualified if fit fails'}


def main():
    plan={'arms':ARMS,'directions':['R65_pure-parent','learned-parent','native_mean-parent','native_median-parent','tail_corrected_mean-parent'],
          'objective':'minimize normalized MSE + .001 coefficient squared norm',
          'constraints':'Other four training metrics <= min(parent,middle); RMSE<=parent; signed coefficient L1<=.5 and each signed part<=.25',
          'bound':'Each component delta clipped at .2parent; L1<=.5 => added correction <=.1parent. Existing middle correction retained.',
          'reason':'A uniform positive mean shift is not selective enough; signed expert differences can correct correlated errors while the four absolute-loss risks are constrained.',
          'selection':'Paired global versus predicted-peak gate, all coefficient fits strictly pre-origin, same formal construction. No official-score fitted coefficients.'}
    (P/'constrained_stack_plan.json').write_text(json.dumps(plan,indent=2))
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));raw=np.load(P/'r65_pure_inputs.npz');r65={o:raw[str(o)] for o in OS}
    anchors={o:middle(o,bank,y[:o-290]) for o in OS};preds={};fits={}
    for arm in ARMS:
        ds={o:directions(o,bank,y[:o-290],r65,arm) for o in OS}
        for o in EVAL+[1728]:
            w,info=fit(o,bank,y[:o-290],ds,anchors);fits[f'{arm}_{o}']=info;preds[f'{arm}_{o}']=anchors[o]+ds[o]@w
            print(arm,o,info['success'],info['training_gain_pct'],info['weights'],flush=True)
    result={'plan':plan,'fits':fits,'candidates':summarize(preds,bank,y,ARMS)}
    np.savez_compressed(P/'constrained_stack_predictions.npz',**preds);(P/'constrained_stack_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
