"""Five-seed feature-independent PIT bagging; old cumulative target, current guards."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse,time
import numpy as np
from scipy.optimize import minimize
import bag_core as r

class Score:
    def __init__(self,method=None,control=False,synthetic=None):
        self.origins=r.DEV
        if synthetic is None:
            ds=[r.design(o,method,control) for o in self.origins]
            y=np.stack([r.ev.Data().values[o:o+r.H] for o in self.origins])
            b=np.stack([v[0] for v in ds]);d=np.stack([v[1] for v in ds])
        else:b,d,y=synthetic
        self.k=d.shape[-1];self.shape=b.shape[1:]
        self.raw_b=b;self.raw_d=d
        self.b=b.reshape(len(b),-1)/1e6;self.d=d.reshape(len(b),-1,self.k)/1e6
        self.y=y.reshape(len(b),-1)/1e6;self.n=self.y.shape[1]
        self.w=np.zeros((len(b),4,self.n));self.w[:,0]=1/self.n;self.w[:,1]=100/self.y/self.n
        for f in range(len(b)):
            for j,t in enumerate([.3,1.]):
                mask=self.y[f]>=t;assert mask.any()
                self.w[f,j+2,mask]=100/self.y[f,mask]/mask.sum()
        self.ref=np.array([[r.ev.metrics(yy,bb)[k] for k in r.ev.KEYS] for yy,bb in zip(y,b)])
        self.ref[:,:2]/=1e6;self.cache=None
        if synthetic is None:
            old=np.array([[r.ev.metrics(y[i],r.ev.load(r.TARGET/f'{o}.npy'))[key] for key in r.ev.KEYS] for i,o in enumerate(self.origins)])
            old[:,:2]/=1e6;self.target_factor=self.ref/old
        else:self.target_factor=np.ones_like(self.ref)
    def calc(self,x):
        if self.cache is not None and np.array_equal(x,self.cache[0]):return self.cache[1:]
        e=self.b+np.einsum('fnk,k->fn',self.d,x)-self.y
        rmse=np.sqrt(np.mean(e*e,1))
        vals=np.einsum('fmn,fn->fm',self.w,abs(e))
        grad=np.einsum('fmn,fn,fnk->fmk',self.w,np.sign(e),self.d)
        rg=np.einsum('fn,fnk->fk',e,self.d)/self.n/rmse[:,None]
        v=np.column_stack([vals[:,0],rmse,vals[:,1:]])/self.ref
        g=np.concatenate([grad[:,:1],rg[:,None],grad[:,1:]],1)/self.ref[...,None]
        self.cache=x.copy(),v,g
        return v,g
    def predictions(self,x):
        # Preserve the direct recipe's arithmetic, rather than rescale by 1e6.
        return {o:self.raw_b[i]+self.raw_d[i]@x for i,o in enumerate(self.origins)}

def penalty(x):
    lam=np.array([.01]) if len(x)==1 else np.array([.001,.01])
    return float(np.sum(lam*x*x)),2*lam*x

def run_fit(method,excluded,control=False):
    score=Score(method,control);protected=[i for i in range(5) if i!=excluded];k=score.k
    def fun(x):
        v,j=score.calc(x);p,pg=penalty(x)
        return float((v*score.target_factor).mean()+p),(j*score.target_factor[...,None]).mean((0,1))+pg
    def con(x):
        v,j=score.calc(x)
        return np.r_[(1.02-v).ravel(),(1.02-v*score.target_factor).ravel(),1-v.mean(0)[protected]],np.vstack([-j.reshape(-1,k),-(j*score.target_factor[...,None]).reshape(-1,k),-j.mean(0)[protected]])
    opt=minimize(lambda x:fun(x)[0],np.zeros(k),jac=lambda x:fun(x)[1],method='SLSQP',
        bounds=[(0.,.6)]*(k-1)+[(-.005,.005)],
        constraints=[dict(type='ineq',fun=lambda x:con(x)[0],jac=lambda x:con(x)[1])],
        options=dict(maxiter=300,ftol=1e-11))
    predictions=score.predictions(opt.x);report=r.ev.evaluate(predictions);target=r.ev.evaluate(predictions,reference=r.TARGET)
    np.testing.assert_allclose(score.calc(opt.x)[0]*score.target_factor,target['ratios'],rtol=0,atol=1e-11)
    np.testing.assert_allclose(score.calc(opt.x)[0],report['ratios'],rtol=0,atol=1e-11)
    bounded=bool(np.isfinite(opt.x).all() and abs(opt.x[-1])<=.005+1e-12 and (k==1 or 0<=opt.x[0]<=.6))
    feasible=bool(bounded and con(opt.x)[0].min()>=-r.TOL)
    name=('calibration_control' if control else method)+'_exclude_'+('none' if excluded is None else r.ev.KEYS[excluded])
    folder=r.ROOT/'runs/development'/name;folder.mkdir(parents=True,exist_ok=True)
    records={}
    for o,p in predictions.items():
        path=folder/f'{o}.npy';assert not path.exists();np.save(path,p)
        records[str(o)]=dict(path=path.relative_to(r.P).as_posix(),sha256=r.sha(path))
    row=dict(name=name,method=method,control=control,excluded=excluded,coefficients=opt.x.tolist(),
        optimizer_success=bool(opt.success),optimizer_message=str(opt.message),iterations=int(opt.nit),
        feasible=feasible,minimum_slack=float(con(opt.x)[0].min()),current=report,target=target,
        actual_user_eligible=report['eligible'],eligible_for_freeze=bool(method in r.MAIN and not control and feasible and report['eligible']),
        optimizer_success_required=False,predictions=records)
    r.write(folder/'result.json',row)
    print('BAG_FIT',name,report['mean_gain_percent'],report['metric_wins'],row['eligible_for_freeze'],flush=True)
    return row

def make_experts():
    r.guard();bindings={};checks=[];data=r.ev.Data()
    for o in r.DEV:
        experts,points=r.build(o,persist=True)
        original=r.base.library(o,data.values)
        poison=data.values.copy();poison[o:]=1e12
        changed=r.base.library(o,poison);prefix=r.base.library(o,data.values[:o])
        for a,b,c in zip(original,changed,prefix):
            np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a,c)
        paths=[r.ROOT/'runs/experts'/name/f'{o}.npy' for name in r.METHODS]
        paths += [r.ROOT/'runs/seeds'/str(seed)/f'{o}.npy' for seed in r.SEEDS]
        paths += [r.ROOT/'runs/banks'/f'{o}.{suffix}' for suffix in ['npz','json']]
        for path in paths:bindings[path.relative_to(r.P).as_posix()]=r.sha(path)
        checks.append(dict(origin=o,all_library_inputs_equal_under_all_cell_future_poison=True,prefix_truncation=True,bank_selection_excludes_features=True))
        print('BAG_EXPERTS',o,flush=True)
    r.write(r.ROOT/'runs/expert_binding.json',dict(files=bindings,checks=checks,protocol_sha256=r.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.sha(r.ROOT/'source_registration.json')))

def verify():
    r.guard();binding=r.read(r.ROOT/'runs/expert_binding.json')
    for path,digest in binding['files'].items():assert r.sha(r.P/path)==digest
    gradients=[]
    for method in r.METHODS:
        score=Score(method);x=np.array([.02345,.0001234]);v,j=score.calc(x)
        for k in range(2):
            d=np.eye(2)[k]*1e-7
            err=float(np.max(abs((score.calc(x+d)[0]-score.calc(x-d)[0])/2e-7-j[...,k])))
            assert err<.001;gradients.append(dict(method=method,coefficient=k,max_abs=err))
        np.testing.assert_allclose(v,r.ev.evaluate(score.predictions(x))['ratios'],rtol=0,atol=1e-11)
    r.write(r.ROOT/'runs/verification.json',dict(passed=True,gradients=gradients,canonical_metrics=True,
        expert_binding_sha256=r.sha(r.ROOT/'runs/expert_binding.json'),no_CONFIRMATION_scores=True))

def search():
    r.guard();assert r.read(r.ROOT/'runs/verification.json')['passed']
    rows=[run_fit(method,excluded) for method in r.METHODS for excluded in r.EXCLUDES]
    controls=[run_fit(r.MAIN[0],excluded,True) for excluded in r.EXCLUDES]
    r.write(r.ROOT/'runs/development.json',dict(rows=rows,controls=controls,total_fits=len(rows)+len(controls)))
    eligible=[x for x in rows if x['eligible_for_freeze']]
    key=lambda x:(-(x['current']['metric_wins']==5),-round(x['target']['mean_gain_percent'],7),
                  sum(v*v for v in x['coefficients']),x['name'])
    chosen=[]
    for row in sorted(eligible,key=key):
        if any(row['method']==x['method'] and np.allclose(row['coefficients'],x['coefficients'],rtol=1e-9,atol=1e-10) for x in chosen):continue
        chosen.append(row)
        if len(chosen)==2:break
    control_best=sorted([x for x in rows+controls if x['actual_user_eligible'] and x['feasible'] and not x['eligible_for_freeze']],key=key)
    r.write(r.ROOT/'runs/frozen.json',dict(selected=chosen,development_sha256=r.sha(r.ROOT/'runs/development.json'),
        protocol_sha256=r.sha(r.ROOT/'protocol.json'),source_registration_sha256=r.sha(r.ROOT/'source_registration.json'),
        verification_sha256=r.sha(r.ROOT/'runs/verification.json'),best_diagnostic_control=control_best[:1],
        CONF_not_read=True,historical_windows_previously_exposed=True,created_unix=time.time()))
    print('BAG_FROZEN',[x['name'] for x in chosen],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['make_experts','verify','search'])
    globals()[ap.parse_args().command]()
