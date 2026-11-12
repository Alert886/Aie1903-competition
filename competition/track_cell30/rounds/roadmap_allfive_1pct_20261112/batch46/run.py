"""Check shared persistent forecast-error modes before spending risk-selection budget."""
import sys,importlib.util,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('coupling46_core41',HERE.parent/'batch41/state_model.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
read=core.read;write=core.write;prior=core.prior
def phi(f):return (f[1:]*f[:-1]).sum(0)/(f[:-1]**2).sum(0)
def model(z,ages):
    mu,sigma,beta,u=core.moments(z,ages)
    c=u.T@u/len(u);np.testing.assert_allclose(np.diag(c),1.,rtol=1e-12,atol=1e-12)
    ev,vec=np.linalg.eigh(c);idx=np.argsort(ev)[::-1];ev=ev[idx];vec=vec[:,idx]
    assert ev[-1]>-1e-10
    v=vec[:,:3];f=u@v;raw_phi=phi(f)
    fraction=float(ev[:3].sum()/ev.sum());eligible=bool(fraction>=.30 and raw_phi[0]>=.95)
    residual=1-(v*v*ev[:3][None]).sum(1);assert residual.min()>=-1e-10
    return {'mu':mu.tolist(),'sigma':sigma.tolist(),'beta':beta,'loadings':v.tolist(),'eigenvalues':ev.tolist(),
        'factor_phi_raw':raw_phi.tolist(),'factor_phi':np.clip(raw_phi,0,.999).tolist(),'last_factor':f[-1].tolist(),
        'idiosyncratic_variance':np.maximum(residual,0).tolist(),'leading3_variance_fraction':fraction,
        'activation_pass':eligible,'history_times':len(z)}
def distribution(m,zero=False):
    mu=np.array(m['mu']);sd=np.array(m['sigma']);v=np.array(m['loadings']);lam=np.array(m['eigenvalues'][:3])
    p=np.zeros(3) if zero else np.array(m['factor_phi']);decay=p[None]**np.arange(1,290)[:,None]
    mean=mu[None]+m['beta']*np.arange(289)[:,None]/288+sd[None]*((decay*np.array(m['last_factor'])[None])@v.T)
    var=sd[None]**2*(np.array(m['idiosyncratic_variance'])[None]+(lam[None]*(1-decay**2))@(v*v).T)
    assert np.isfinite(mean).all() and np.isfinite(var).all() and (var>0).all()
    return mean,var
def main():
    if (HERE/'selection.json').exists():raise FileExistsError('Decision frozen already')
    source=core.ROOT/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
    assert core.sha(source)=='6c5cb04191f336a292aca51e75f6719239ca83d6e091b3bf640f70cf99ab70ae'
    frame=pd.read_csv(source,index_col=0,nrows=860);assert (pd.to_datetime(frame.index).dayofweek<5).all()
    models={};saved={};frozen=read(HERE.parent/'batch41/models.json')
    for o in (861,1150):
        z,age,t,s=core.history(o,frame);m=model(z,age);models[str(o)]=m
        for key in ('mu','sigma'):np.testing.assert_array_equal(m[key],frozen[str(o)][key])
        assert m['beta']==frozen[str(o)]['beta']
        saved.update({f'{o}_z':z,f'{o}_age':age,f'{o}_time':t,f'{o}_issued':s})
        print('FACTOR_ACTIVATION',o,'variance3',m['leading3_variance_fraction'],'PC1phi',m['factor_phi_raw'][0],'eligible',m['activation_pass'],flush=True)
    np.savez_compressed(HERE/'history_diagnostic.npz',**saved);write(HERE/'models.json',models)
    activated=all(m['activation_pass'] for m in models.values())
    if not activated:
        write(HERE/'selection.json',{'arms':{},'models':models,'activation_passed':False,'performance_evaluated':False,
            'chosen_before1439':None,'eligible_before1439':False,'selection_frozen':True,'late1439_built_or_scored':False,
            'accepted_upgrade':False,'official_submission':False,'reason':'Persistent shared-factor prerequisite absent; close without outer risk selection.'})
        return
    bank={};fields={};max_identity=0.
    for o in (861,1150):
        m=models[str(o)];a,b=distribution(m,True);x,y=core.distribution(frozen[str(o)],False)
        np.testing.assert_allclose(a,x,rtol=1e-12,atol=1e-12);np.testing.assert_allclose(b,y,rtol=1e-12,atol=1e-12)
        max_identity=max(max_identity,float(np.max(abs(b-y))))
        mean,var=distribution(m);p=prior.t.load_base(o);points,trace=core.decode(p,mean,var)
        bank[o]=np.clip(points-p[...,None],-.15*p[...,None],.15*p[...,None]);fields.update({f'{o}_mean':mean,f'{o}_variance':var,str(o):bank[o]})
    np.savez_compressed(HERE/'fit_heads.npz',**fields)
    fit_frame=pd.read_csv(source,index_col=0,nrows=1149);fit=prior.fit(fit_frame,bank)
    refs=read(HERE.parent/'batch41/selection.json')['arms'];control=max([f['min_fit_gain_pct'] for f in refs.values()]+[read(HERE.parent/'batch13/selection.json')['arms']['direct']['min_fit_gain_pct']])
    inc=fit['min_fit_gain_pct']-control;eligible=bool(fit['success'] and fit['min_fit_gain_pct']>=.1 and inc>=.01)
    write(HERE/'selection.json',{'arms':{'coupled_factors':fit},'models':models,'activation_passed':True,'performance_evaluated':True,
        'minimum_increment_pp':inc,'phi0_static_variance_identity_maxabs':max_identity,'chosen_before1439':'coupled_factors' if eligible else None,
        'eligible_before1439':eligible,'selection_frozen':True,'late1439_built_or_scored':False,'accepted_upgrade':False,'official_submission':False})
    print('FACTOR_FIT',fit['min_fit_gain_pct'],'increment',inc,'eligible',eligible,flush=True)
    if eligible:write(HERE/'FREEZE.json',{'weights':fit['signed_weights'],'plan_sha256':core.sha(HERE/'PREDECLARED.json'),'next_required':'Once-only1439 fit and fullcrossparent validation; no currentofficial eligibility.'})
if __name__=='__main__':main()
