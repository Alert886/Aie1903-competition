"""Finite causal-MA input fits with matched raw and calibration controls."""
import sys, time, argparse
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import minimize
import smoothclock as t
sys.path.insert(0, str(t.P/'branch_transfer_20261018'))
import branch as shared
NAMES = [v['name'] for v in t.configs()]

class Score(shared.Score):
    def __init__(self, name, calibration=False, synthetic=False):
        data=t.c.Data(); self.origins=t.c.DEV; ds=[]
        for o in self.origins:
            if synthetic:
                g=t.array(t.G,o); past=data.values[:o]; q=t.pre.anchor_smooth(past,g,6)*1.025
                d=np.stack([t.direction(past,g,q,6),g],axis=-1); ds.append((g,d))
            else: ds.append(t.design(o,name,calibration))
        self.k=ds[0][1].shape[-1]
        self.b=np.stack([b.ravel() for b,d in ds])/1e6
        self.d=np.stack([d.reshape(-1,self.k) for b,d in ds])/1e6
        self.y=np.stack([data.values[o:o+289].ravel() for o in self.origins])/1e6
        self.n=self.y.shape[1]; self.w=np.zeros((len(self.origins),4,self.n))
        self.w[:,0]=1/self.n; self.w[:,1]=100/self.y/self.n
        for i in range(len(self.origins)):
            for j,threshold in enumerate([.3,1.]):
                mask=self.y[i]>=threshold
                assert mask.any()
                self.w[i,2+j,mask]=100/self.y[i,mask]/mask.sum()
        self.refs={}
        for name,path in [('target',t.c.BASE),('published',t.G)]:
            self.refs[name]=np.array([[t.c.metrics(data.values[o:o+289],t.array(path,o))[k]
                for k in t.c.METRICS] for o in self.origins]); self.refs[name][:,:2]/=1e6
        self.cache=None

report=shared.report

def regularizer(x):
    lam=np.array([.01]) if len(x)==1 else np.array([.001,.01])
    return float(np.sum(lam*x*x)),2*lam*x

def constraints(score,x,excluded,objective='mean'):
    v,g=score.calc(x[:score.k]); protected=[i for i in range(5) if i!=excluded]
    value=np.r_[(1.02-v['target']).ravel(),(1.02-v['published']).ravel(),1-v['published'].mean(0)[protected]]
    grad=np.vstack([-g['target'].reshape(-1,score.k),-g['published'].reshape(-1,score.k),-g['published'].mean(0)[protected]])
    if objective=='balanced':
        value=np.r_[value,1-v['published'].mean(),x[-1]-v['published'].mean(0)[protected]]
        grad=np.vstack([np.c_[grad,np.zeros(len(grad))],np.r_[-g['published'].mean((0,1)),0.][None],
            np.c_[-g['published'].mean(0)[protected],np.ones(len(protected))]])
    return value,grad

def objective_value(score,x,objective):
    v,g=score.calc(x[:score.k]);pen,pg=regularizer(x[:score.k])
    if objective=='mean':return v['target'].mean()+pen,g['target'].mean((0,1))+pg
    return x[-1]+.05*v['target'].mean()+pen,np.r_[.05*g['target'].mean((0,1))+pg,1.]

def fit_one(name,excluded,objective,calibration=False):
    score=Score(name,calibration)
    bounds=[(0,1)]*(score.k-1)+[(-.005,.005)]
    initial=np.zeros(score.k)
    if objective=='balanced':bounds.append((.8,1.02));initial=np.r_[initial,1.]
    result=minimize(lambda x:objective_value(score,x,objective),initial,jac=True,method='SLSQP',bounds=bounds,
        constraints=[dict(type='ineq',fun=lambda x:constraints(score,x,excluded,objective)[0],
                          jac=lambda x:constraints(score,x,excluded,objective)[1])],
        options=dict(maxiter=300,ftol=1e-11))
    finite=bool(np.isfinite(result.x).all())
    assert finite,'Nonfinite optimization output is a failure; do not score.'
    coefficients=result.x[:score.k];pred=score.predictions(coefficients)
    assert all(np.isfinite(p).all() and (p>=0).all() for p in pred.values())
    summaries={ref:report(pred,t.c.DEV,path) for ref,path in [('target',t.c.BASE),('published',t.G)]}
    for ref in summaries:
        np.testing.assert_allclose(score.calc(coefficients)[0][ref],[r['ratios'] for r in summaries[ref]['folds']],rtol=0,atol=1e-11)
    slack=float(constraints(score,result.x,excluded,objective)[0].min())
    bounded=all(lo-t.TOL<=x<=hi+t.TOL for x,(lo,hi) in zip(result.x,bounds))
    feasible=bool(finite and bounded and slack>=-t.TOL)
    identifier=('calibration_control' if calibration else name)+'_'+objective+'_exclude_'+('none' if excluded is None else t.c.METRICS[excluded])
    folder=t.ROOT/'runs/development'/identifier;folder.mkdir(parents=True,exist_ok=True);records={}
    for o,p in pred.items():
        path=folder/f'{o}.npy';assert not path.exists();np.save(path,p)
        records[str(o)]=dict(path=path.relative_to(t.P).as_posix(),sha256=t.c.sha(path))
    row=dict(name=identifier,structure=name,excluded=excluded,objective=objective,control=calibration,
        matched_raw_control=name=='raw_ma1',coefficients=coefficients.tolist(),
        optimizer_vector=result.x.tolist(),epigraph_z=float(result.x[-1]) if objective=='balanced' else None,
        optimizer_success=bool(result.success),optimizer_message=str(result.message),
        minimum_slack=slack,finite_bounded=bool(finite and bounded),feasible=feasible,
        eligibility_requires_optimizer_success=False,**summaries,
        eligible_for_freeze=bool(not calibration and feasible and all(r['eligible'] for r in summaries.values())),predictions=records)
    t.write(folder/'result.json',row);return row

def verification(synthetic=False):
    t.guard();checks=[]
    for name in (['synthetic_only'] if synthetic else NAMES):
        s=Score(name,synthetic=synthetic); x=np.array([.021234,.0001234]);v,g=s.calc(x)
        for j in range(2):
            step=np.eye(2)[j]*1e-7
            plus=s.calc(x+step)[0];minus=s.calc(x-step)[0]
            for ref in ['target','published']:
                error=float(abs((plus[ref]-minus[ref])/2e-7-g[ref][...,j]).max())
                assert error<.001
                checks.append(dict(name=name,reference=ref,parameter=j,max_error=error))
            _,pg=regularizer(x)
            assert abs((regularizer(x+step)[0]-regularizer(x-step)[0])/2e-7-pg[j])<1e-9
        for ref,path in [('target',t.c.BASE),('published',t.G)]:
            r=report(s.predictions(x),t.c.DEV,path)
            np.testing.assert_allclose(v[ref],[row['ratios'] for row in r['folds']],rtol=0,atol=1e-11)
    return checks

def verify():
    t.guard();assert t.read(t.ROOT/'runs/model_verification_dev.json')['passed']
    t.write(t.ROOT/'runs/verification.json',dict(passed=True,gradients=verification(),
        canonical_metrics_consistent=True,protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),
        source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'),CONF_read=False))

def search():
    t.guard();assert t.read(t.ROOT/'runs/verification.json')['passed']
    assert not (t.ROOT/'runs/development.json').exists()
    rows=[];controls=[]
    for name in NAMES:
        for objective in t.OBJECTIVES:
            for excluded in t.EXCLUDES:
                r=fit_one(name,excluded,objective);rows.append(r)
                print('SMOOTH_FIT',r['name'],r['published']['mean_gain_percent'],r['published']['metric_wins'],r['eligible_for_freeze'],flush=True)
    for objective in t.OBJECTIVES:
        for excluded in t.EXCLUDES:controls.append(fit_one(NAMES[0],excluded,objective,True))
    t.write(t.ROOT/'runs/development.json',dict(candidates=rows,controls=controls))

def freeze():
    t.guard();dev=t.read(t.ROOT/'runs/development.json')
    assert len(dev['candidates'])==48 and len(dev['controls'])==12
    eligible=[r for r in dev['candidates'] if r['eligible_for_freeze']]
    key=lambda r:(r['published']['metric_wins']!=5,-round(r['target']['mean_gain_percent'],7),sum(v*v for v in r['coefficients']),r['name'])
    chosen=[]
    for r in sorted(eligible,key=key):
        duplicate=any(all(np.allclose(np.load(t.P/r['predictions'][str(o)]['path'],allow_pickle=False),
            np.load(t.P/q['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-10,atol=1e-6) for o in t.c.DEV) for q in chosen)
        if not duplicate:chosen.append(r)
        if len(chosen)==2:break
    t.write(t.ROOT/'runs/frozen.json',dict(created_unix=time.time(),selected=chosen,
        protocol_sha256=t.c.sha(t.ROOT/'protocol.json'),source_registration_sha256=t.c.sha(t.ROOT/'source_registration.json'),
        development_sha256=t.c.sha(t.ROOT/'runs/development.json'),verification_sha256=t.c.sha(t.ROOT/'runs/verification.json'),
        CONF_not_read=True,post_confirmation_exploration=True,independent_blind_validation=False))
    print('SMOOTH_FROZEN',[r['name'] for r in chosen],flush=True)

def confirm():
    t.guard();f=t.release();assert not (t.ROOT/'runs/confirmation.json').exists()
    assert f['development_sha256']==t.c.sha(t.ROOT/'runs/development.json')
    assert f['verification_sha256']==t.c.sha(t.ROOT/'runs/verification.json')
    for recipe in f['selected']:
        for entry in recipe['predictions'].values():assert t.c.sha(t.P/entry['path'])==entry['sha256']
    paths=[path for o in t.c.ALL+[1728] for path in [t.G/f'{o}.npy',t.c.BASE/f'{o}.npy']]
    for name in sorted({r['structure'] for r in f['selected']}):
        for o in t.c.ALL+[1728]:
            folder=t.ROOT/'runs/forecasts'/name
            paths.extend([folder/f'{o}.npy',folder/f'{o}.json'])
            paths.append(t.P/t.read(folder/f'{o}.json')['native_path'])
    t.write(t.ROOT/'runs/confirmation_binding.json',dict(
        frozen_sha256=t.c.sha(t.ROOT/'runs/frozen.json'),release_sha256=t.c.sha(t.ROOT/'confirmation_release.json'),
        input_sha256={p.relative_to(t.P).as_posix():t.c.sha(p) for p in paths}))
    sys.path.insert(0,str(t.P/'foundation_gate_20261018'));from predict_frozen import write_official
    data=t.c.Data();rows=[]
    for recipe in f['selected']:
        pred={}
        for o in t.c.ALL+[1728]:
            g,d=t.design(o,recipe['structure']);pred[o]=g+d@np.array(recipe['coefficients'])
            assert np.isfinite(pred[o]).all() and (pred[o]>=0).all()
            if o in t.c.DEV:
                np.testing.assert_allclose(pred[o],np.load(t.P/recipe['predictions'][str(o)]['path'],allow_pickle=False),rtol=1e-14,atol=1e-8)
        folder=t.ROOT/'runs/final'/recipe['name'];folder.mkdir(parents=True,exist_ok=True);paths={}
        for o,p in pred.items():
            path=folder/f'{o}.npy';assert not path.exists();np.save(path,p)
            paths[str(o)]=dict(path=path.relative_to(t.P).as_posix(),sha256=t.c.sha(path))
        csv=folder/'candidate_official.csv'
        write_official(csv,pred[1728],data.timestamps[1728:].strftime('%Y-%m-%d %H:%M:%S').tolist(),data.columns)
        summaries={ref:{label:report(pred,origins,path) for label,origins in [('development',t.c.DEV),('confirmation',t.c.CONF),('all',t.c.ALL)]} for ref,path in [('target',t.c.BASE),('published',t.G)]}
        ok=all(summaries[r]['all']['eligible'] for r in summaries)
        rows.append(dict(name=recipe['name'],recipe=recipe,**summaries,qualifies_upgrade=ok,
            one_percent_met=bool(ok and summaries['target']['all']['mean_gain_percent']>=1),predictions=paths,
            official_csv=dict(path=csv.relative_to(t.P).as_posix(),sha256=t.c.sha(csv),shape=[289,218])))
    t.write(t.ROOT/'runs/confirmation.json',dict(candidates=rows,
        retained=next((r['name'] for r in rows if r['qualifies_upgrade']),None),
        frozen_sha256=t.c.sha(t.ROOT/'runs/frozen.json'),release_sha256=t.c.sha(t.ROOT/'confirmation_release.json'),
        post_confirmation_exploration=True,independent_blind_validation=False,additional_tuning=False))
    print('SMOOTH_CONFIRM',[(r['name'],r['qualifies_upgrade']) for r in rows],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['verify','search','freeze','confirm']);a=p.parse_args();globals()[a.mode]()
