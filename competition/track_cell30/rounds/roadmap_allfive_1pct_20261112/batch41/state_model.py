import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'batch07'))
import visible_training as visible
import signed_teacher as prior
from common import ROOT,read,write
NODES,WEIGHTS=np.polynomial.hermite.hermgauss(31);NODES=NODES*np.sqrt(2);WEIGHTS=WEIGHTS/np.sqrt(np.pi)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def history(o,frame):
    z=[];ages=[];indices=[];sources=[]
    for s,rows in visible.visible_rows(o).items():
        h=np.array(rows,int);idx=s+h;assert s<o and idx.max()<o
        y=frame.iloc[idx-290].to_numpy(dtype=float);p=prior.t.load_base(s)[h]
        assert y.shape==p.shape and (y>0).all() and (p>0).all()
        z.append(np.arcsinh(((y-p)/p)/.15));ages.extend(h);indices.extend(idx);sources.extend([s]*len(h))
    z=np.concatenate(z);ages=np.array(ages);indices=np.array(indices);sources=np.array(sources)
    assert np.isfinite(z).all() and np.array_equal(indices,np.arange(336,o)) and (sources<indices+1).all()
    return z,ages,indices,sources
def moments(z,ages):
    age=ages/288;center=age-age.mean()
    beta=float(np.sum(center[:,None]*(z-z.mean(0)))/(30*np.sum(center**2)))
    mu=(z-beta*age[:,None]).mean(0);residual=z-mu-beta*age[:,None]
    sigma=np.maximum(np.sqrt(np.mean(residual**2,axis=0)),1e-6)
    return mu,sigma,beta,residual/sigma
def kalman(u,phi,kappa):
    q=kappa*(1-phi**2);r=1-kappa;m=np.zeros(30);v=kappa;loss=0.
    for observation in u:
        a=phi*m;predvar=phi**2*v+q;innovation=observation-a;s=predvar+r
        assert s>0
        loss+=.5*(30*np.log(s)+np.sum(innovation**2)/s)
        k=predvar/s;m=a+k*innovation;v=(1-k)*predvar
    return float(loss/u.size),m,float(v)
def fit(z,ages):
    mu,sigma,beta,u=moments(z,ages)
    result=minimize(lambda v:kalman(u,float(v[0]),float(v[1]))[0],np.array([.9,.5]),method='L-BFGS-B',
        bounds=[(0,.999),(1e-6,1-1e-6)],options={'maxiter':100,'ftol':1e-10,'gtol':1e-6})
    phi,kappa=map(float,result.x);nll,m,v=kalman(u,phi,kappa)
    assert np.isfinite(result.fun) and np.isfinite(m).all() and v>=0
    return {'mu':mu.tolist(),'sigma':sigma.tolist(),'beta':beta,'phi':phi,'kappa':kappa,'last_state_mean':m.tolist(),
        'last_state_variance':v,'innovation_nll_per_point':nll,'success':bool(result.success),
        'status':str(result.message),'iterations':int(result.nit),'evaluations':int(result.nfev),'history_times':len(z)}
def distribution(model,dynamic=True,phi_override=None):
    h=np.arange(1,290)[:,None];age=np.arange(289)[:,None]/288
    mu=np.array(model['mu']);sigma=np.array(model['sigma']);phi=model['phi'] if phi_override is None else phi_override
    mean=mu[None]+model['beta']*age;variance=np.broadcast_to(sigma[None]**2,(289,30)).copy()
    if dynamic:
        decay=phi**h;mean=mean+sigma[None]*decay*np.array(model['last_state_mean'])[None]
        variance=variance*(1+decay**2*(model['last_state_variance']-model['kappa']))
    assert np.isfinite(mean).all() and np.isfinite(variance).all() and (variance>0).all()
    return mean,variance
def median(v,w,fallback):
    total=w.sum(0);index=(w.cumsum(0)<total[None]/2).sum(0).clip(0,len(v)-1)
    return np.where(total>1e-12,np.take_along_axis(v,index[None],axis=0)[0],fallback)
def decode(p,mean,variance):
    zz=mean[None]+np.sqrt(variance)[None]*NODES[:,None,None]
    raw=p[None]*(1+.15*np.sinh(zz));assert np.isfinite(raw).all()
    support=np.maximum(raw,0);mass=np.broadcast_to(WEIGHTS[:,None,None],support.shape)
    assert (np.diff(support,axis=0)>=0).all() and abs(WEIGHTS.sum()-1)<1e-12
    center=median(support,mass,support[15]);inverse=mass/np.maximum(support,1)
    actions=np.stack([center,(mass*support).sum(0),*[median(support,inverse*m,center) for m in (support>0,support>=3e5,support>=1e6)]],axis=-1)
    return actions,{'raw_negative_support_points':int((raw<0).sum()),'maximum_physical_support':float(support.max())}
def main():
    dest=HERE/'selection.json'
    if dest.exists():raise FileExistsError(dest)
    frame=pd.read_csv(ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv',index_col=0)
    assert not (pd.to_datetime(frame.index).dayofweek>=5).any()
    banks={'static':{},'dynamic':{}};saved={};models={};traces={}
    for o in (861,1150):
        z,age,idx,source=history(o,frame);model=fit(z,age);models[str(o)]=model
        mean0,var0=distribution(model,False);a,b=distribution(model,True,phi_override=0)
        np.testing.assert_array_equal(mean0,a);np.testing.assert_array_equal(var0,b)
        saved[f'{o}_history_z']=z;saved[f'{o}_history_age']=age;saved[f'{o}_history_target_rows']=idx;saved[f'{o}_history_source']=source
        p=prior.t.load_base(o)
        for arm in banks:
            mean,variance=distribution(model,arm=='dynamic');actions,trace=decode(p,mean,variance)
            delta=np.clip(actions-p[...,None],-.15*p[...,None],.15*p[...,None]);banks[arm][o]=delta
            saved[f'{o}_{arm}_mean']=mean;saved[f'{o}_{arm}_variance']=variance;saved[f'{o}_{arm}']=delta;traces[f'{o}_{arm}']=trace
        print('ERROR_STATE_PREFIX_FIT',o,'phi',model['phi'],'kappa',model['kappa'],'success',model['success'],flush=True)
    np.savez_compressed(HERE/'fit_heads.npz',**saved);write(HERE/'models.json',models)
    if not all(m['success'] for m in models.values()):
        write(dest,{'arms':{},'prefix_MLE_failed':True,'models':models,'chosen_before1439':None,'eligible_before1439':False,
            'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False});return
    fits={a:prior.fit(frame,b) for a,b in banks.items()};old=read(HERE.parent/'batch13/selection.json')['arms']['direct']['min_fit_gain_pct']
    inc=fits['dynamic']['min_fit_gain_pct']-max(fits['static']['min_fit_gain_pct'],old)
    eligible=bool(all(v['success'] for v in fits.values()) and fits['dynamic']['min_fit_gain_pct']>=.1 and inc>=.01)
    write(dest,{'arms':fits,'prefix_MLE_failed':False,'dynamic_increment_over_static_and_old_scalar_pp':inc,
        'models':models,'quadrature_traces':traces,'phi0_static_identity_passed':True,'plan_sha256':sha(HERE/'PREDECLARED.json'),
        'chosen_before1439':'dynamic' if eligible else None,'eligible_before1439':eligible,'selection_frozen':True,
        'static_not_fallback':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('Errorstate FIT',{a:v['min_fit_gain_pct'] for a,v in fits.items()},'increment',inc,'eligible',eligible,flush=True)
if __name__=='__main__':main()
