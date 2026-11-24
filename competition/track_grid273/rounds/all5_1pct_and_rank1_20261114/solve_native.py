"""Finite, constrained native-mixture experiment. No official-label access."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize

P=Path(__file__).resolve().parent
H=289
ORIGINS=(861,1150,1439,1728)
CORE=np.array([0,1,3,4])
LABELS=['MAE','RMSE','MAPE','masked_1e4','masked_1e5']

def score(y,p):
    e=np.abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e))]+[100*np.mean(e[m]/y[m]) for m in [y>0,y>=1e4,y>=1e5]])

def build(o,ta,qt,g12,g4):
    b=ta[f'{o}_GPU1'].astype(float)
    e=[qt[f'q50_{o}'],qt[f'mean_{o}'],qt[f'b10000_{o}'],qt[f'b100000_{o}'],
       .5*g12[f'ch2_asinh20k_{o}'][10]+.5*g12[f'ch2_pow25_{o}'][10],
       g4[f'g4_l1_{o}'],g4[f'g4_l2_{o}'],ta[f'{o}_V12']]
    # All forecasts nonnegative. The per-region weights are a convex combination.
    e=np.stack(e,axis=-1).astype(float)
    e=np.minimum(e,b[...,None]*1.75+2000)
    e[...,2]=np.minimum(qt[f'b10000_{o}'],b+30000)
    e[...,3]=np.minimum(qt[f'b100000_{o}'],b+130000)
    e=np.maximum(e,0)
    lb=np.log10(b+1)
    s=expit((lb[...,None]-np.array([4.,5.,6.]))/.18)
    gates=np.stack([1-s[...,0],s[...,0]-s[...,1],s[...,1]-s[...,2],s[...,2]],-1)
    d=(gates[...,None]*(e-b[...,None])[...,None,:]).reshape(H,273,32)
    assert np.all(gates>=0) and np.allclose(gates.sum(-1),1)
    return b,d

class Risk:
    def __init__(self,y,b,d):
        self.y=y.ravel(); self.b=b.ravel(); self.d=d.reshape(-1,d.shape[-1]); self.baseline=score(y,b)
        n=len(self.y); a=np.zeros((4,n)); a[0]=1/n
        for j,m in enumerate([self.y>0,self.y>=1e4,self.y>=1e5],1): a[j,m]=100/(m.sum()*self.y[m])
        self.a=a; self.last=None
    def value_grad(self,w):
        if self.last is not None and np.array_equal(self.last,w): return self.cached
        raw=self.b+self.d@w
        pred=np.maximum(raw,0); e=pred-self.y; active=(raw>0)
        rmse=np.sqrt(np.mean(e*e)); ab=self.a@abs(e)
        ga=(self.a*(np.sign(e)*active)[None])@self.d
        gr=((e*active)@self.d)/(len(e)*rmse)
        val=np.array([ab[0],rmse,*ab[1:]])
        jac=np.vstack([ga[0],gr,*ga[1:]])
        self.last=w.copy(); self.cached=(1-val/self.baseline,-jac/self.baseline[:,None])
        return self.cached

def main():
    y=pd.read_csv(P/'inputs/weekday_train.csv').iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,273)
    truth=lambda o:y[o-290:o-290+H]
    ta=np.load(P/'inputs/teammate_aligned.npz'); qt=np.load(P/'native_mixture.npz')
    g12=np.load(P/'g1_g2_trained.npz'); g4=np.load(P/'g4_heavy_itrans.npz')
    banks={o:build(o,ta,qt,g12,g4) for o in ORIGINS}
    rs=[Risk(truth(o),*banks[o]) for o in [861,1150]]
    pool=Risk(np.concatenate([truth(o) for o in [861,1150]]),np.concatenate([banks[o][0] for o in [861,1150]]),np.concatenate([banks[o][1] for o in [861,1150]]))
    official=np.array([127890.4981,553327.6034,512.4291,49.413,41.5171])
    target=np.array([126106.791822,547794.327366,507.304809,43.532181,39.5216])
    need=(1-target/official)[CORE]
    n=32
    # Directional numeric check includes the actual deployed nonnegative map.
    w=np.full(n,.04); vec=np.random.default_rng(1903).normal(size=n); eps=1e-6
    gn=(pool.value_grad(w+eps*vec)[0]-pool.value_grad(w-eps*vec)[0])/(2*eps)
    ga=pool.value_grad(w)[1]@vec
    assert np.allclose(gn,ga,rtol=.02,atol=1e-5),(gn,ga)
    print('gradient check passed',flush=True)
    row=np.zeros((4,n))
    for j in range(4):row[j,j*8:(j+1)*8]=1
    def objective(x):
        w=x[:n]; gain,jac=pool.value_grad(w)
        reg=.0003*np.sum(w*w)
        return -x[-1]-.03*gain[CORE].mean()+reg,np.r_[-.03*jac[CORE].mean(0)+.0006*w,-1.]
    def constraints(x):
        w=x[:n]; g,j=pool.value_grad(w)
        vals=[g[CORE]-need*x[-1],np.array([g[2]]),1-row@w]
        jacs=[np.column_stack([j[CORE],-need]),np.r_[j[2],0][None],np.column_stack([-row,np.zeros(4)])]
        for r in rs:
            gr,jr=r.value_grad(w)
            vals.append(gr); jacs.append(np.column_stack([jr,np.zeros(5)]))
        return np.concatenate(vals),np.vstack(jacs)
    results=[]; feasible=[]
    for initial in [0.,.04]:
        res=minimize(objective,np.r_[np.full(n,initial),0.],jac=True,method='SLSQP',bounds=[(0,1)]*n+[(0,5)],
                     constraints=[{'type':'ineq','fun':lambda x:constraints(x)[0],'jac':lambda x:constraints(x)[1]}],options={'ftol':1e-9,'maxiter':400})
        violation=float(constraints(res.x)[0].min())
        rec={'success':bool(res.success),'message':str(res.message),'min_constraint':violation,'progress':float(res.x[-1]),'weights':res.x[:-1].tolist()}
        results.append(rec); print('solve',rec,flush=True)
        if res.success and violation>=-1e-7:feasible.append(res)
    if not feasible:
        (P/'native_result.json').write_text(json.dumps({'qualified':False,'solver_runs':results},indent=2)); raise RuntimeError('No feasible successful solve')
    best=min(feasible,key=lambda r:r.fun); w=best.x[:-1]
    frozen={'weights':w.tolist(),'experts':['native_median','native_mean','native_b1e4','native_b1e5','G1_median','G4_l1','G4_l2','V12'],'gates_log10':[4,5,6],'solver_runs':results}
    (P/'native_frozen.json').write_text(json.dumps(frozen,indent=2))
    preds={o:np.maximum(banks[o][0]+banks[o][1]@w,0) for o in ORIGINS}
    result={'metrics_order':LABELS,'solver_runs':results,'windows':{},'blind':False,'new_sunday_labels_read':False}
    for o in ORIGINS[:-1]:
        m=score(truth(o),preds[o]); mb=score(truth(o),banks[o][0]); gain=100*(1-m/mb)
        result['windows'][str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':gain.tolist()}; print(o,np.round(m,5),np.round(gain,5),flush=True)
    yt=np.concatenate([truth(o) for o in ORIGINS[:-1]]); pp=np.concatenate([preds[o] for o in ORIGINS[:-1]]); bb=np.concatenate([banks[o][0] for o in ORIGINS[:-1]])
    m=score(yt,pp); mb=score(yt,bb); est=official*m/mb
    result['pooled']={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/mb)).tolist()}
    result['heuristic_official_estimate_not_score']=est.tolist()
    result['target_met_in_heuristic_only']=bool(np.all(est[CORE]<=target[CORE]))
    result['qualified']=False # no independent confirmation of leaderboard scores
    np.savez_compressed(P/'native_predictions.npz',**{f'p_{o}':p for o,p in preds.items()})
    (P/'native_result.json').write_text(json.dumps(result,indent=2));print('DONE',result['pooled'],flush=True)

if __name__=='__main__': main()
