"""Bounded Timestral/LSTM routing. Fits only completed weekday windows."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from round33_protocol import ROOT,H,METRICS,metrics,write,read,sha
from round41_fit import at_quantile

OUT=ROOT.parent/'round42_cell30_midrange_20261104'
DATA=ROOT.parent/'round41_cell30_sunday_holdout_20261103/weekday_train.csv'
ORIGINS=(432,721,1010);ALL=ORIGINS+(1438,)
METHODS=('high_only_learned','middle_plain','middle_quantile','middle_history')

def mature(o):return [s for s in ORIGINS if s+H<=o]

def historic_q75(y,o):
    clock=np.arange(o)%288
    return np.stack([np.quantile(y[:o][clock==c],.75,axis=0) for c in np.arange(o,o+H)%288])

def design(t,l,q75,h75,method):
    high=np.clip((np.minimum(t,l)-1e6)/1e6,0,1)
    dh=high*np.clip(l-t,-.2*t,.2*t)/1e6
    if method=='high_only_learned':return dh[...,None]
    x=np.log(np.maximum(t,1));lo,hi=np.log([3e5,1e6]);mid=(lo+hi)/2
    g=np.maximum(0,np.minimum((x-lo)/(mid-lo),(hi-x)/(hi-mid)))
    if method in ('middle_quantile','middle_history'):g*=np.clip((1.3e6-q75)/3e5,0,1)
    if method=='middle_history':g*=np.clip((1.3e6-h75)/3e5,0,1)
    return np.stack([dh,-.1*t*g/1e6],axis=-1)

def risks(y,p,d):
    err=p-y;v=[];jac=[]
    for mask,square in [(np.ones(y.shape,bool),False),(np.ones(y.shape,bool),True),(y>=1,False),(y>=1,True),((y>=.3)&(y<1),False)]:
        assert mask.any(),'each training group must contain protected traffic ranges'
        e=err[mask];dd=d[mask];n=len(e)
        if square:
            value=np.sqrt(np.mean(e*e)+1e-24);grad=(e@dd)/(n*value)
        else:value=abs(e).mean();grad=np.sign(e)@dd/n
        v.append(value);jac.append(grad)
    return np.array(v),np.stack(jac)

def fit(blocks,objective_kind='worst'):
    assert objective_kind in ('worst','mean')
    dim=blocks[0][2].shape[-1];prior=np.r_[.25,np.zeros(dim-1)]
    scales=[risks(y,t+d@prior,d)[0].clip(1e-12) for y,t,d in blocks]
    def calc(w):
        vv=[];jj=[]
        for (y,t,d),s in zip(blocks,scales):
            v,j=risks(y,t+d@w,d);vv.append(v/s);jj.append(j/s[:,None])
        return np.stack(vv),np.stack(jj)
    def objective(z):
        e=z[:dim]-prior
        if objective_kind=='mean':
            v,j=calc(z[:dim])
            return v.mean()+.01*(e@e),np.r_[j.mean(axis=(0,1))+.02*e,0.]
        return z[-1]+.01*(e@e),np.r_[.02*e,1.]
    def constraint(z):
        v,j=calc(z[:dim]);return np.r_[(1-v).ravel(),(z[-1]-v).ravel()]
    def jac(z):
        v,j=calc(z[:dim]);j=j.reshape(-1,dim)
        return np.r_[np.c_[-j,np.zeros(len(j))],np.c_[-j,np.ones(len(j))]]
    sol=minimize(objective,np.r_[prior,1.],jac=True,method='SLSQP',bounds=[(0,.5)]+[(0,1)]*(dim-1)+[(0,1)],
        constraints=[dict(type='ineq',fun=constraint,jac=jac)],options=dict(maxiter=150,ftol=1e-9))
    feasible=bool(np.min(constraint(sol.x))>=-1e-7)
    accepted=bool(sol.success and feasible and np.isfinite(sol.x).all())
    weights=sol.x[:dim] if accepted else prior
    return dict(weights=weights.tolist(),objective_kind=objective_kind,accepted=accepted,message=str(sol.message),iterations=int(sol.nit),
        constraint_min=float(min(constraint(sol.x))),training_ratios=calc(weights)[0].tolist())

def predict(y,o,t,ds,objective_kind='worst'):
    prior=mature(o);dim=ds[o].shape[-1];w0=np.r_[.25,np.zeros(dim-1)]
    p=t[o]+1e6*(ds[o]@w0);groups=[]
    for group in range(5) if prior else []:
        mask=np.arange(30)%5==group;train=~mask
        blocks=[(y[s:s+H,train].ravel()/1e6,t[s][:,train].ravel()/1e6,ds[s][:,train].reshape(-1,dim)) for s in prior]
        m=fit(blocks,objective_kind);p[:,mask]=t[o][:,mask]+1e6*(ds[o][:,mask]@np.array(m['weights']))
        groups.append(dict(excluded_cells=np.flatnonzero(mask).tolist(),model=m))
    assert np.isfinite(p).all() and (p>=0).all()
    assert np.max(abs(p-t[o])/np.maximum(t[o],1))<=.10000001
    return p,dict(origin=o,mature_origins=prior,last_label=max(prior)+H-1 if prior else None,groups=groups)

def flow_scores(y,p):
    e=p-y;mid=(y>=3e5)&(y<1e6);hi=y>=1e6
    return dict(middle_MAE=float(abs(e[mid]).mean()),middle_bias=float(e[mid].mean()),
        high_MAE=float(abs(e[hi]).mean()),high_RMSE=float(np.sqrt(np.mean(e[hi]**2))))

def main():
    assert (OUT/'plan.json').exists() and not (OUT/'results.json').exists(),'Fixed run only; read previous scores instead of retuning.'
    frame=pd.read_csv(DATA);y=frame.iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,30) and (pd.to_datetime(frame.iloc[:,0]).dt.dayofweek<5).all()
    t={};l={};q75={};h75={}
    for o in ALL:
        meta=read(OUT/f'experts/timestral/{o}/complete.json');q=np.load(OUT/f'experts/timestral/{o}/quantiles.npy')
        assert meta['weekday_inputs_only']
        t[o]=at_quantile(q,np.array(meta['levels']),.5);q75[o]=at_quantile(q,np.array(meta['levels']),.75)
        members=[]
        for seed in (42,1903):
            folder=OUT/f'experts/lstm/{o}/{seed}';m=read(folder/'complete.json')
            assert m['last_training_label']<o and m['reload_equal'] and m['future_mutation_equal']
            members.append(np.load(folder/'prediction.npy'))
        l[o]=np.mean(members,axis=0);h75[o]=historic_q75(y,o)
    dh={o:design(t[o],l[o],q75[o],h75[o],'high_only_learned') for o in ALL}
    pool={'Timestral':t,'pure_LSTM':l,'half_mix':{o:.5*(t[o]+l[o]) for o in ALL},
        'high_only_fixed':{o:t[o]+.25*1e6*dh[o][...,0] for o in ALL}}
    records={};diagnostics=[]
    for method in METHODS:
        ds={o:design(t[o],l[o],q75[o],h75[o],method) for o in ALL};pool[method]={}
        for o in ALL:
            pool[method][o],records[f'{method}_{o}']=predict(y,o,t,ds)
            if o in ORIGINS and method!='high_only_learned':
                touched=ds[o][...,1]<0;truth=y[o:o+H]
                diagnostics.append(dict(method=method,origin=o,correctable_points=int(touched.sum()),
                    actually_high_points=int((touched&(truth>=1e6)).sum()),
                    actually_middle_points=int((touched&(truth>=3e5)&(truth<1e6)).sum())))
        print('COMPLETE',method,flush=True)
    # All four recipes finished before evaluating any of the new weekday comparisons.
    for name,ps in pool.items():
        folder=OUT/'predictions'/name;folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'prediction_{o}.npy',p)
    write(OUT/'models.json',records)
    rows=[];folds=[];truth=np.concatenate([y[o:o+H] for o in ORIGINS])
    ref=metrics(truth,np.concatenate([t[o] for o in ORIGINS]));rf=flow_scores(truth,np.concatenate([t[o] for o in ORIGINS]))
    for name,ps in pool.items():
        p=np.concatenate([ps[o] for o in ORIGINS]);score=metrics(truth,p);flow=flow_scores(truth,p)
        mw=0;dw=0
        for o in ORIGINS:
            actual=y[o:o+H];a=metrics(actual,ps[o]);b=metrics(actual,t[o]);f=flow_scores(actual,ps[o]);r=flow_scores(actual,t[o])
            mw+=f['middle_MAE']<r['middle_MAE']-1e-8;dw+=np.mean(a/b)<1-1e-10
            folds.append(dict(model=name,origin=o,start=str(pd.to_datetime(frame.iloc[0,0])+pd.Timedelta(minutes=5*o)),
                **dict(zip(METRICS,a)),**f))
        wins=int(np.sum(score<ref-1e-8));protected=bool(np.all(score[:2]<=ref[:2]+1e-8) and flow['high_MAE']<=rf['high_MAE']+1e-8 and flow['high_RMSE']<=rf['high_RMSE']+1e-8)
        qualified=bool(wins>=4 and protected and mw>=2 and dw>=2)
        rows.append(dict(model=name,**dict(zip(METRICS,score)),**flow,metric_wins=wins,middle_day_wins=int(mw),mean_five_day_wins=int(dw),qualified=qualified))
    result=pd.DataFrame(rows);result.to_csv(OUT/'comparison.csv',index=False);pd.DataFrame(folds).to_csv(OUT/'per_day.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'guard_diagnostics.csv',index=False)
    accepted=[r for r in rows if r['qualified']]
    selected=min(accepted,key=lambda r:max(r['MAE']/ref[0],r['RMSE']/ref[1]))['model'] if accepted else 'Timestral'
    write(OUT/'results.json',dict(rows=rows,selected=selected,any_qualified=bool(accepted),
        no_sunday_evaluation=True,no_submission=True,origins=list(ORIGINS),source_sha256=sha(__file__),
        caveat='selection on three previously exposed weekday forward windows; not an independent confirmation, not an official score estimate'))
    print(result.to_string(index=False));print('SELECTED',selected,flush=True)

if __name__=='__main__':main()
