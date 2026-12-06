"""Split the existing bounded correction by its known forecast-time sign."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
P=Path(__file__).resolve().parent;OLD=P.parent/'uniform_official_20261115'
sys.path.insert(0,str(OLD))
from cdf_joint import OS,H,EVAL,resolved,score,masses,weighted_median


def middle(o,bank,y):
    b=bank[f'latest_{o}'];q=bank[f'quantiles_{o}']
    m,_=masses(o,bank,y,'group')
    act=weighted_median(q,m/np.maximum(q,1)*(q>=1e6),b)
    lower=np.maximum(2*(m*(q>=1e6)).sum(0)-1,0)**2
    upper=np.maximum(1-2*(m*(q>=3e6)).sum(0),0)**2
    return b+.25*lower*np.clip(act-b,-.2*b,.2*b)*upper


def evaluate(y,b,d):
    y=y.ravel();b=b.ravel();d=d.reshape(-1,2);n=len(y);base=score(y,b)
    a=np.zeros((4,n));a[0]=1/n
    for j,mask in enumerate([y>0,y>=3e5,y>=1e6],1):a[j,mask]=100/(mask.sum()*y[mask])
    def ev(w):
        e=b+d@w-y;la=a@abs(e);rm=np.sqrt(np.mean(e*e));loss=np.r_[la[0],rm,la[1:]]
        ja=(a*np.sign(e))@d;jr=e@d/(n*rm);jac=np.vstack([ja[0],jr,ja[1:]])
        return 1-loss/base,-jac/base[:,None]
    return ev


def fit(o,bank,y,ds):
    ix,ch=resolved(o);ix=np.array(ix);b=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);d=np.stack([ds[s][h] for s,h in ch]);yt=y[ix-290]
    assert ix.min()>=290 and ix.max()<o and len(ix)==len(set(ix))
    ev=evaluate(yt,b,d);old,_=ev(np.ones(2));floor=np.maximum(old,0);floor[1]=0
    def con(x):
        g,j=ev(x[:2]);return np.r_[g-x[2],g-floor],np.vstack([np.column_stack([j,-np.ones(5)]),np.column_stack([j,np.zeros(5)])])
    def fun(x):return -x[2]+.0001*np.sum((x[:2]-1)**2),np.r_[.0002*(x[:2]-1),-1]
    res=minimize(fun,np.r_[1.,1.,min(old.min(),0)],jac=True,method='SLSQP',bounds=[(0,2),(0,2),(-.1,.1)],constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':300,'ftol':1e-12})
    success=bool(res.success and np.isfinite(res.x).all() and con(res.x)[0].min()>=-1e-8)
    w=res.x[:2] if success else np.zeros(2)
    return w,{'success':success,'message':str(res.message),'coefficients':w.tolist(),'min_training_target':int(ix.min()),'max_training_target':int(ix.max()),'old_gain_pct':(100*old).tolist(),'fit_gain_pct':(100*ev(w)[0]).tolist(),'constraint_floor_pct':(100*floor).tolist(),'fallback':'exact parent when constrained problem fails; fallback does not preserve middle gains'}


def summarize(preds,bank,y,arms):
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL]);baseline=score(yy,bb)
    original=np.concatenate([middle(o,bank,y) for o in EVAL]);midscore=score(yy,original);out={}
    for arm in arms:
        rows={}
        for o in EVAL:
            yt=y[o-290:o-290+H];b=bank[f'latest_{o}'];p=preds[f'{arm}_{o}']
            rows[str(o)]={'metrics':score(yt,p).tolist(),'gain_pct':(100*(1-score(yt,p)/score(yt,b))).tolist()}
        p=np.concatenate([preds[f'{arm}_{o}'] for o in EVAL]);metrics=score(yy,p);gain=100*(1-metrics/baseline);vsmid=100*(1-metrics/midscore)
        rows['pooled']={'metrics':metrics.tolist(),'gain_pct':gain.tolist(),'increment_vs_middle_pct':vsmid.tolist(),'all_five_positive':bool((gain>1e-6).all()),'preserves_four_middle_gains':bool((vsmid[[0,2,3,4]]>=-1e-7).all())}
        band={}
        for lo,hi in [(0,3e5),(3e5,1e6),(1e6,3e6),(3e6,np.inf)]:
            mask=(yy>=lo)&(yy<hi);band[str(int(lo))]={'count':int(mask.sum()),'MSE_change':float((((p-yy)**2-(bb-yy)**2)[mask]).sum()/yy.size),'MAE_change':float(((abs(p-yy)-abs(bb-yy))[mask]).sum()/yy.size)}
        rows['true_bands_diagnostic_only']=band;out[arm]=rows;print(arm,rows['pooled'],flush=True)
    return out


def main():
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=dict(np.load(OLD/'inputs/parent_native.npz'));ds={};preds={};fits={}
    saved=np.load(OLD/'peak_protected_predictions.npz')
    for o in OS:
        b=bank[f'latest_{o}'];p=middle(o,bank,y[:o-290]);delta=p-b
        ds[o]=np.stack([np.maximum(delta,0),np.minimum(delta,0)],-1)
        if o!=336:np.testing.assert_allclose(p,saved[f'middle_confidence_{o}'],atol=1e-7,rtol=0)
    for o in EVAL+[1728]:
        b=bank[f'latest_{o}'];preds[f'up_only_{o}']=b+ds[o][...,0]
        w,info=fit(o,bank,y[:o-290],ds);preds[f'asymmetric_{o}']=b+ds[o]@w;fits[str(o)]=info
        print(o,info,flush=True)
    results={'config':json.loads((P/'PLAN.json').read_text()),'fits':fits,'candidates':summarize(preds,bank,y,['up_only','asymmetric'])}
    np.savez_compressed(P/'asymmetric_predictions.npz',**preds)
    (P/'asymmetric_results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
