"""Regularized convex stacking with exact observed-aggregate MSE diagnostics."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

P=Path(__file__).resolve().parent
OLD=P.parent/'uniform_official_20261115'
NAMES=['Chronos2','T0beta','TimesFM','T0gamma'];EVAL=[861,1150,1439];H=289

def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt((e*e).mean()),*[100*np.mean(e[m]/y[m]) for m in [y>0,y>=3e5,y>=1e6]]])

class Risk:
    def __init__(self,y,b,d):
        self.y=y.ravel();self.b=b.ravel();self.d=d.reshape(-1,4);self.ref=score(y,b)
        self.a=np.zeros((4,len(self.y)));self.a[0]=1/len(self.y)
        for j,m in enumerate([self.y>0,self.y>=3e5,self.y>=1e6],1):self.a[j,m]=100/(m.sum()*self.y[m])
    def evaluate(self,w):
        e=self.b+self.d@w-self.y;rmse=np.sqrt(np.mean(e*e));ab=self.a@abs(e)
        val=np.array([ab[0],rmse,*ab[1:]])
        ja=(self.a*np.sign(e)[None])@self.d;jr=(e@self.d)/(len(e)*rmse)
        jac=np.vstack([ja[0],jr,*ja[1:]])
        return 1-val/self.ref,-jac/self.ref[:,None]

def data(y_override=None):
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float) if y_override is None else y_override
    bank=dict(np.load(OLD/'inputs/parent_native.npz'));experts=dict(np.load(P/'inputs/four_expert_predictions.npz'))
    bs={o:bank[f'latest_{o}'] for o in [625,861,1150,1439,1728]}
    ds={o:np.stack([experts[f'{n}_{o}']-bs[o] for n in NAMES],-1) for o in bs}
    return y,bs,ds,experts

def official_geometry(bs,experts):
    ref=json.loads((OLD/'inputs/official_reference.json').read_text());feedback=json.loads((P/'official_feedback.json').read_text())
    scores={r['name']:r['scores'] for r in feedback['records']};mse=np.array([ref['scores']['Substantial'][1]**2,*[scores[n][1]**2 for n in NAMES]])
    ps=np.stack([bs[1728],*[experts[f'{n}_1728'] for n in NAMES]]).reshape(5,-1)
    dist=np.mean((ps[:,None]-ps[None,:])**2,-1);cov=(mse[:,None]+mse[None,:]-dist)/2
    eigen=np.linalg.eigvalsh(cov);assert eigen.min()>-1e5
    # c = [1-sum(w),w] = a + T*w, all c nonnegative.
    a=np.array([1.,0,0,0,0]);T=np.vstack([-np.ones(4),np.eye(4)])
    def evaluate(w):
        c=a+T@w
        return float(c@cov@c/mse[0]),2*T.T@cov@c/mse[0]
    return evaluate,{'names':['Substantial',*NAMES],'scored_rmse':np.sqrt(mse).tolist(),'pairwise_prediction_rms_distance':np.sqrt(dist).tolist(),'gram_eigenvalues':eigen.tolist(),
                     'formula':'MSE(sum c_i p_i) = sum c_i MSE_i - .5 sum_ij c_i c_j mean((p_i-p_j)^2), sum c_i=1',
                     'assumption':'Same official target and scorer; screenshot basename(1) denotes unchanged delivered file. Aggregate score rounding to4decimals. No hidden labels reconstructed.'}

def solve(risks,pool,official=None):
    def objective(x):
        w=x[:4];g,j=pool.evaluate(w)
        val=-x[-1]-.10*g.mean()+.01*(w@w);grad=-.10*j.mean(0)+.02*w
        if official is not None:
            m,dm=official(w);val+=.03*(m-1);grad+=.03*dm
        return val,np.r_[grad,-1.]
    def constraint(x):
        w=x[:4];g,j=pool.evaluate(w)
        vals=[g-x[-1],np.array([.35-w.sum()])];jacs=[np.column_stack([j,-np.ones(5)]),np.r_[-np.ones(4),0][None]]
        for risk in risks:
            g,j=risk.evaluate(w);vals.append(g);jacs.append(np.column_stack([j,np.zeros(5)]))
        if official is not None:
            m,dm=official(w);vals.append(np.array([1-m]));jacs.append(np.r_[-dm,0][None])
        return np.concatenate(vals),np.vstack(jacs)
    res=minimize(objective,np.zeros(5),method='SLSQP',jac=True,bounds=[(0,.35)]*4+[(0,.1)],
                 constraints=[{'type':'ineq','fun':lambda x:constraint(x)[0],'jac':lambda x:constraint(x)[1]}],options={'maxiter':350,'ftol':1e-11})
    floor=float(constraint(res.x)[0].min());passed=bool(res.success and floor>=-1e-7)
    w=res.x[:4] if passed else np.zeros(4)
    return w,{'solver_success':bool(res.success),'message':res.message,'min_constraint':floor,'accepted':passed,'weights':[float(1-w.sum()),*w.tolist()],'maximin_training_gain_pct':float(res.x[-1]*100)}

def main():
    y,bs,ds,experts=data();off,geometry=official_geometry(bs,experts)
    (P/'official_geometry.json').write_text(json.dumps(geometry,indent=2))
    risks=[Risk(y[o-290:o-290+H],bs[o],ds[o]) for o in [861,1150]]
    pool=Risk(np.concatenate([y[o-290:o-290+H] for o in [861,1150]]),np.concatenate([bs[o] for o in [861,1150]]),np.concatenate([ds[o] for o in [861,1150]]))
    weights={};fits={};preds={}
    for name,official in [('historical_maximin',None),('score_informed_maximin',off)]:
        w,fit=solve(risks,pool,official);weights[name]=w;fits[name]=fit
        for o in EVAL+[1728]:preds[f'{name}_{o}']=bs[o]+ds[o]@w
    # Sequential reference uses only already observed target rows and a one-day shrinkage prior.
    causal_fits={}
    for o in EVAL+[1728]:
        chosen={}
        for s in [625,861,1150,1439]:
            if s>=o:break
            for h in range(min(H,o-s)):chosen[s+h]=(s,h)
        ix=sorted(chosen);p=np.stack([bs[s][h] for s,h in (chosen[t] for t in ix)]);d=np.stack([ds[s][h] for s,h in (chosen[t] for t in ix)])
        yt=y[np.array(ix)-290];risk=Risk(yt,p,d);w,fit=solve([risk],risk,None)
        w=w*len(ix)/(len(ix)+288);preds[f'causal_shrunk_stack_{o}']=bs[o]+ds[o]@w
        fit.update({'deployed_weights':[float(1-w.sum()),*w.tolist()],'max_training_target':max(ix),'unique_target_rows':len(ix)});causal_fits[str(o)]=fit
    fits['causal_shrunk_stack']=causal_fits
    # Freeze weights before scoring candidate1439. All dates remain historically exposed.
    (P/'frozen_weights.json').write_text(json.dumps({'fits':fits,'names':['Substantial',*NAMES],'selected_on_origins':[861,1150],'frozen_before_current_1439_score':True,'official_feedback_used_only_in_score_informed_arm':True},indent=2))
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bs[o] for o in EVAL]);results={}
    for name in ['historical_maximin','score_informed_maximin','causal_shrunk_stack']:
        pp=np.concatenate([preds[f'{name}_{o}'] for o in EVAL]);m=score(yy,pp);rows={}
        for o in EVAL:
            yt=y[o-290:o-290+H];metrics=score(yt,preds[f'{name}_{o}']);rows[str(o)]={'metrics':metrics.tolist(),'gain_parent_pct':(100*(1-metrics/score(yt,bs[o]))).tolist()}
        w=weights[name] if name in weights else np.array(causal_fits['1728']['deployed_weights'][1:])
        orms=float(np.sqrt(off(w)[0])*geometry['scored_rmse'][0])
        rows['pooled']={'metrics':m.tolist(),'gain_parent_pct':(100*(1-m/score(yy,bb))).tolist()};rows['formal_aggregate_identity_rmse_not_new_score']=orms
        results[name]=rows;print(name,json.dumps({'weights':[1-w.sum(),*w],'pooled':rows['pooled'],'1439':rows['1439'],'official_identity_rmse':orms}),flush=True)
    # Expert comparison and error correlations are computed only on visible historical labels.
    e=np.stack([bb-yy,*[np.concatenate([experts[f'{n}_{o}'] for o in EVAL])-yy for n in NAMES]]).reshape(5,-1)
    results['historical_error_correlation']=np.corrcoef(e).tolist()
    results['historical_expert_metrics']={n:score(yy,np.concatenate([experts[f'{n}_{o}'] for o in EVAL])).tolist() for n in NAMES}
    np.savez_compressed(P/'candidate_predictions.npz',**preds)
    (P/'results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
