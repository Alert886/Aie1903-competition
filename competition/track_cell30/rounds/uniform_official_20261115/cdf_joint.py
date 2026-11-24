"""Same-parent, chronological distribution decisions and finite ablations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

P=Path(__file__).resolve().parent;OS=[336,625,861,1150,1439,1728];H=289
EVAL=[861,1150,1439]
ARMS=['nominal_joint','global_joint','group_joint','group_median','group_mean','group_mask1m','prequential_fair']

def score(y,p):
    e=abs(y-p);assert np.min(y)>0
    return np.array([e.mean(),np.sqrt((e*e).mean()),100*np.mean(e/y),100*np.mean(e[y>=3e5]/y[y>=3e5]),100*np.mean(e[y>=1e6]/y[y>=1e6])])

def resolved(o):
    chosen={}
    for s in OS:
        if s>=o:break
        for h in range(min(H,o-s)):chosen[s+h]=(s,h)
    ix=sorted(chosen)
    return ix,[chosen[t] for t in ix]

def group(b):return np.searchsorted([3e5,1e6,3e6],b)

def masses(o,bank,weekday,mode):
    levels=bank['levels'];nom=np.diff(np.r_[0,(levels[1:]+levels[:-1])/2,1]); q=bank[f'quantiles_{o}'].astype(float)
    ix,chosen=resolved(o)
    if mode=='nominal' or not ix:return np.broadcast_to(nom[:,None,None],q.shape).copy(),{'max_target':None,'groups':0}
    true=weekday[np.array(ix)-290];histq=np.stack([bank[f'quantiles_{s}'][:,h,:] for s,h in chosen],1)
    histb=np.stack([bank[f'latest_{s}'][h] for s,h in chosen]);bound=(histq[:-1]+histq[1:])/2
    counts=(true[None]<=bound);cdf=counts.mean((1,2));nomcdf=np.cumsum(nom)[:-1]
    globalcdf=.5*nomcdf+.5*cdf;globalmass=np.diff(np.r_[0,globalcdf,1])
    out=np.broadcast_to(globalmass[:,None,None],q.shape).copy()
    if mode=='group':
        hg=group(histb);fg=group(bank[f'latest_{o}'])
        for k in range(4):
            mask=hg==k;n=int(mask.sum());strength=min(.5,n/(n+4000))
            if n<200:continue
            localcdf=counts[:,mask].mean(1)
            c=(1-strength)*globalcdf+strength*localcdf
            w=np.diff(np.r_[0,c,1]);out[:,fg==k]=w[:,None]
    assert out.min()>=-1e-12 and np.allclose(out.sum(0),1)
    return out,{'min_target':min(ix),'max_target':max(ix),'unique_target_rows':len(ix),'groups':4 if mode=='group' else 1}

def weighted_median(q,w,fb):
    c=np.cumsum(w,0);idx=(c>=c[-1][None]/2).argmax(0)
    return np.where(c[-1]>1e-16,np.take_along_axis(q,idx[None],0)[0],fb)

def decisions(q,m,b,ref):
    mu=np.sum(m*q,0);med=weighted_median(q,m,b);wm=m/np.maximum(q,1)
    mp=weighted_median(q,wm,b);m3=weighted_median(q,wm*(q>=3e5),b);m6=weighted_median(q,wm*(q>=1e6),b)
    # Surrogate normalized RMSE has derivative (p-EY)/RMSE_ref^2.
    weights=np.array([.30,.30,.10,.15,.15])
    p3=max(float((m*(q>=3e5)).sum(0).mean()),.01);p6=max(float((m*(q>=1e6)).sum(0).mean()),.01)
    coeff=weights[0]/ref[0]+100*weights[2]/(np.maximum(q,1)*ref[2])
    coeff=coeff+100*weights[3]*(q>=3e5)/(np.maximum(q,1)*ref[3]*p3)+100*weights[4]*(q>=1e6)/(np.maximum(q,1)*ref[4]*p6)
    aw=m*coeff
    lo=np.zeros_like(b);hi=np.maximum(q[-1],b*2)
    for _ in range(45):
        mid=(lo+hi)/2;grad=(aw*np.sign(mid[None]-q)).sum(0)+weights[1]*(mid-mu)/(ref[1]**2)
        pos=grad>0;hi=np.where(pos,mid,hi);lo=np.where(pos,lo,mid)
    return {'median':med,'mean':mu,'mape':mp,'mask300k':m3,'mask1m':m6,'joint':(lo+hi)/2}

def fit_fair(o,bank,actionbank,weekday):
    ix,ch=resolved(o);b=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);Y=weekday[np.array(ix)-290]
    D=np.stack([actionbank[s][h] for s,h in ch]);n=Y.size;Y=Y.ravel();B=b.ravel();D=D.reshape(n,6)
    baseline=score(Y,B);a=np.zeros((4,n));a[0]=1/n
    for j,mask in enumerate([Y>0,Y>=3e5,Y>=1e6],1):a[j,mask]=100/(mask.sum()*Y[mask])
    def ev(w):
        e=B+D@w-Y;ab=a@abs(e);rm=np.sqrt(np.mean(e*e));v=np.r_[ab[0],rm,ab[1:]]
        ja=(a*np.sign(e))@D;jr=(e@D)/(n*rm)
        J=np.vstack([ja[0],jr,ja[1:]])
        return 1-v/baseline,-J/baseline[:,None]
    def fun(x):
        g,j=ev(x[:-1]);w=x[:-1]
        return -x[-1]+.002*(w@w),np.r_[.004*w,-1]
    def con(x):
        g,j=ev(x[:-1]);return np.r_[g-x[-1],.35-x[:-1].sum()],np.vstack([np.column_stack([j,-np.ones(5)]),np.r_[-np.ones(6),0]])
    res=minimize(fun,np.zeros(7),jac=True,method='SLSQP',bounds=[(0,.35)]*6+[(-.01,.1)],constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'maxiter':250,'ftol':1e-10})
    passed=bool(res.success and con(res.x)[0].min()>=-1e-7)
    if not passed:w=np.zeros(6)
    else:w=res.x[:-1]
    return w,{'success':passed,'solver_message':str(res.message),'weights':w.tolist(),'min_constraint':float(con(res.x)[0].min()),'max_target':max(ix),'min_target':min(ix),'fit_gains_pct':(100*ev(w)[0]).tolist()}

def grad_stats(y,b,p):
    e=b-y;d=p-b;n=y.size;g=[np.mean(np.sign(e)*d),np.mean(e*d)/np.sqrt(np.mean(e*e))]
    for mask in [y>0,y>=3e5,y>=1e6]:g.append(100*np.mean(np.sign(e[mask])*d[mask]/y[mask]))
    return g

def main():
    t=time.time();y=pd.read_csv(P/'inputs/weekday.csv').iloc[:,1:].to_numpy(float);bank=np.load(P/'inputs/parent_native.npz');assert y.shape==(1438,30)
    config={'arms':ARMS,'fixed_blend':.25,'action_bound':'.2 * baseline','joint_loss_weights':[.3,.3,.1,.15,.15],
            'global_cdf_empirical_weight':.5,'group_strength':'min(.5,n/(n+4000))','fair_max_total_weight':.35,
            'selection':'fixed ablations; no parameter search on 1439','target_loss':'same five scoring metrics; RMSE optimization surrogate is normalized MSE/2'}
    (P/'cdf_frozen_config.json').write_text(json.dumps(config,indent=2))
    actions={};preds={};provenance={};coefs={}
    for o in OS:
        b=bank[f'latest_{o}'].astype(float);q=bank[f'quantiles_{o}'].astype(float);assert q.shape==(21,289,30)
        ix,ch=resolved(o)
        if ix:
            yy=y[np.array(ix)-290];bb=np.stack([bank[f'latest_{s}'][h] for s,h in ch]);ref=score(yy,bb)
        else:ref=np.array([420000,860000,35,31,26.]) # initialization only, no score-fitted posterior
        per={};pr={}
        for mode in ['nominal','global','group']:
            w,pr[mode]=masses(o,bank,y,mode);per[mode]=decisions(q,w,b,ref)
        action=per['group'];acts=np.stack([action[k] for k in ['median','mean','mape','mask300k','mask1m','joint']],-1)
        actions[o]=np.clip(acts-b[...,None],-.2*b[...,None],.2*b[...,None])
        provenance[str(o)]=pr
        if o==336:continue
        for mode in ['nominal','global','group']:
            preds[f'{mode}_joint_{o}']=b+.25*np.clip(per[mode]['joint']-b,-.2*b,.2*b)
        for kind in ['median','mean','mask1m']:
            preds[f'group_{kind}_{o}']=b+.25*np.clip(action[kind]-b,-.2*b,.2*b)
        w,info=fit_fair(o,bank,actions,y);coefs[str(o)]=info;preds[f'prequential_fair_{o}']=b+actions[o]@w
        print('origin',o,'seconds',round(time.time()-t,2),'fair',info['fit_gains_pct'],flush=True)
    result={'config':config,'provenance':provenance,'fair_fits':coefs,'candidates':{}}
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL]);mb=score(yy,bb)
    for arm in ARMS:
        rows={}
        for o in EVAL:
            yt=y[o-290:o-290+H];base=bank[f'latest_{o}'];pp=preds[f'{arm}_{o}'];m=score(yt,pp)
            rows[str(o)]={'metrics':m.tolist(),'gain_pct':(100*(1-m/score(yt,base))).tolist(),'initial_loss_directional_derivative':grad_stats(yt,base,pp)}
        pp=np.concatenate([preds[f'{arm}_{o}'] for o in EVAL]);m=score(yy,pp)
        rows['pooled']={'metrics':m.tolist(),'gain_pct':(100*(1-m/mb)).tolist()}
        # Exact finite changes by truth band diagnose tradeoffs, never become inference gates.
        de=abs(pp-yy)-abs(bb-yy);de2=(pp-yy)**2-(bb-yy)**2;bands={}
        for lo,hi in [(0,3e5),(3e5,1e6),(1e6,3e6),(3e6,float('inf'))]:
            mask=(yy>=lo)&(yy<hi);bands[str(int(lo))]={'count':int(mask.sum()),'MAE_numerator_change':float(de[mask].sum()),'MSE_numerator_change':float(de2[mask].sum()),'relative_abs_error_change_sum':float((de[mask]/yy[mask]).sum())}
        rows['truth_bands_diagnostic_only']=bands;result['candidates'][arm]=rows;print(arm,rows['pooled']['gain_pct'],flush=True)
    np.savez_compressed(P/'cdf_predictions.npz',**preds)
    (P/'cdf_results.json').write_text(json.dumps(result,indent=2));print('DONE',flush=True)

if __name__=='__main__':main()
