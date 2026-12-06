"""Grid-specific causal low-dimensional residual stacking against exact current parent."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,time,sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

P=Path(__file__).resolve().parent;R=P.parent;OS=[861,1150,1439,1728];H=289

def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in [y>0,y>=1e4,y>=1e5]]])

def load():
    y=pd.read_csv(R/'balanced_transfer_20261115/inputs/weekday_train.csv').iloc[:,1:].to_numpy(float)
    assert y.shape==(1438,273)
    base=dict(np.load(R/'multifamily_6origin_20261115/final_frozen_predictions.npz'))
    native=dict(np.load(R/'balanced_transfer_20261115/inputs/native_mixture.npz'))
    pack=dict(np.load(R/'multifamily_6origin_20261115/inputs/six_origin_foundation_pack.npz'))
    chrono=np.load(R/'all5_1pct_and_rank1_20261114/volume_predictions.npz')
    qi=int(np.flatnonzero(np.isclose(chrono['levels'],.5,rtol=0,atol=1e-12))[0])
    ch={o:chrono[f'q_uniform_{o}'][qi].astype(float) for o in OS}
    return y,base,native,pack,ch

def directions(o,base,native,pack,ch):
    b=base[f'final_{o}'].astype(float);n=lambda k:native[f'{k}_{o}'].astype(float)
    low=lambda p:np.maximum(1-p,0.)**2
    pos=lambda p:np.maximum(p,0.)**2
    p4=n('p10000');p5=n('p100000');p6=pack[f'nat_p1000000_{o}'].astype(float)
    tiny=low(b/5000)*low(p4/.08)
    g4=pos((p4-.65)/.35)*low(p5/.08)*low(b/60000)
    g5=pos(2*p5-1)*low(b/1e6)
    high=pos(2*p6-1)*(1-np.exp(-(b/1e6)**2))
    middle=low(b/1e6)*(1-np.exp(-(b/10000)**2))
    targetmean=(n('mean')+pack[f'chr_raw_mean_{o}']+pack[f'tfm_log_mean_{o}'])/3
    proposals=[tiny*np.minimum(n('b1')-b,0),g4*(n('b10000')-b),g5*(n('b100000')-b),
               high*(targetmean-b),high*(ch[o]-b),middle*(n('q50')-b),
               base[f'prev_round_exact_{o}']-b,high*(n('q60')-b)]
    caps=[.06,.035,.035,.035,.035,.025,.035,.035]
    d=np.stack([np.clip(v,-cap*b,cap*b) for v,cap in zip(proposals,caps)],-1)
    assert d.shape==(289,273,8) and np.isfinite(d).all()
    return b,d

class Risk:
    def __init__(self,y,b,d):
        self.y=y.ravel();self.b=b.ravel();self.d=d.reshape(-1,d.shape[-1]);self.ref=score(y,b)
        self.a=np.zeros((4,len(self.y)));self.a[0]=1/len(self.y)
        for j,m in enumerate([self.y>0,self.y>=1e4,self.y>=1e5],1):self.a[j,m]=100/(m.sum()*self.y[m])
    def evaluate(self,w):
        e=self.b+self.d@w-self.y;rmse=np.sqrt(np.mean(e*e));ab=self.a@abs(e)
        value=np.array([ab[0],rmse,*ab[1:]])
        ja=(self.a*np.sign(e)[None])@self.d;jr=(e@self.d)/(len(e)*rmse)
        jac=np.vstack([ja[0],jr,*ja[1:]])
        return 1-value/self.ref,-jac/self.ref[:,None]

def fit(origin,y,base,bank,config):
    k=config['dimensions'];prior=[s for s in OS if s<origin]
    if not prior:return np.zeros(k),{'cold_start':True,'max_target':None,'weights':[0.]*k,'success':True}
    yy=[];bb=[];dd=[];risks=[];indices=[]
    for s in prior:
        count=min(H,origin-s);ix=np.arange(s,s+count);assert ix.max()<origin
        b,d=bank[s];yt=y[ix-290]
        yy.append(yt);bb.append(b[:count]);dd.append(d[:count,:,:k]);indices.extend(ix.tolist())
        risks.append(Risk(yt,b[:count],d[:count,:,:k]))
    assert len(set(indices))==len(indices)
    pool=Risk(np.concatenate(yy),np.concatenate(bb),np.concatenate(dd))
    allowed=np.ones(k,dtype=bool)
    if config.get('mse_sign_guard'):
        for j in [3,4,6,7]:
            if j<k:
                allowed[j]=all(risk.evaluate(np.zeros(k))[1][1,j]>=-1e-12 for risk in risks)
    def objective(x):
        w=x[:k];g,j=pool.evaluate(w)
        return -x[-1]-.2*g.mean()+config['ridge']*(w@w),np.r_[-.2*j.mean(0)+2*config['ridge']*w,-1.]
    def constraints(x):
        g,j=pool.evaluate(x[:k]);v=[g-x[-1],np.array([config.get('sum_max',2)-x[:k].sum()])]
        jac=[np.column_stack([j,-np.ones(5)]),np.r_[-np.ones(k),0][None]]
        for risk in risks:
            g,j=risk.evaluate(x[:k]);v.append(g);jac.append(np.column_stack([j,np.zeros(5)]))
        return np.concatenate(v),np.vstack(jac)
    opt=minimize(objective,np.zeros(k+1),jac=True,method='SLSQP',bounds=[(0,config.get('coefficient_max',1) if allowed[j] else 0) for j in range(k)]+[(0,.05)],
                 constraints=[{'type':'ineq','fun':lambda x:constraints(x)[0],'jac':lambda x:constraints(x)[1]}],
                 options={'ftol':3e-10,'maxiter':150})
    valid=bool(opt.success and constraints(opt.x)[0].min()>=-1e-7)
    w=opt.x[:k] if valid else np.zeros(k)
    shrink=len(indices)/(len(indices)+288)*config['deployment_scale'];w=w*shrink
    return w,{'cold_start':False,'max_target':max(indices),'unique_target_rows':len(indices),'success':valid,
              'solver_message':opt.message,'deployed_weights':w.tolist(),'shrinkage':shrink,
              'eligible_directions':allowed.tolist(),
              'past_pool_deployed_gain_pct':(100*pool.evaluate(w)[0]).tolist()}

def main():
    tag='guarded_' if '--guarded' in sys.argv else ''
    t0=time.time();y,base,native,pack,ch=load();plan=json.loads((P/('MSE_GUARD_PLAN.json' if tag else 'PLAN.json')).read_text())
    bank={o:directions(o,base,native,pack,ch) for o in OS};pred={};fits={}
    for cfg in plan['arms']:
        n=cfg['id'];fits[n]={}
        for o in OS:
            w,meta=fit(o,y,base,bank,cfg);b,d=bank[o];p=b+d[:,:,:cfg['dimensions']]@w
            assert np.isfinite(p).all() and (p>=0).all() and np.max(abs(p-b)/np.maximum(b,1e-12))<=.120001
            pred[f'{n}_{o}']=p;fits[n][str(o)]=meta
            print(n,o,json.dumps(meta),round(time.time()-t0,2),flush=True)
    (P/(tag+'frozen_fits.json')).write_text(json.dumps(fits,indent=2),encoding='utf8')
    evals={};yy=np.concatenate([y[o-290:o-290+H] for o in OS[:-1]]);bp=np.concatenate([base[f'final_{o}'] for o in OS[:-1]])
    baseline=score(yy,bp)
    for cfg in plan['arms']:
        n=cfg['id'];rows={}
        for o in OS[:-1]:
            yt=y[o-290:o-290+H];m=score(yt,pred[f'{n}_{o}']);bb=score(yt,base[f'final_{o}'])
            rows[str(o)]={'metrics':m.tolist(),'gain_latest_pct':(100*(1-m/bb)).tolist()}
        pooled=score(yy,np.concatenate([pred[f'{n}_{o}'] for o in OS[:-1]]));g=100*(1-pooled/baseline)
        passing=bool((g>0.0001).all() and (np.array([r['gain_latest_pct'] for r in rows.values()])>=-1e-8).all() and (np.array(rows['1439']['gain_latest_pct'])>0).all())
        rows['pooled']={'metrics':pooled.tolist(),'gain_latest_pct':g.tolist()};rows['passed_gate']=passing
        evals[n]=rows
        print('RESULT',n,json.dumps(rows),flush=True)
    eligible=[n for n,r in evals.items() if r['passed_gate']]
    selected=max(eligible,key=lambda n:min(evals[n]['pooled']['gain_latest_pct'])) if eligible else None
    report={'selected':selected,'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5'],'baseline_pooled':baseline.tolist(),
            'results':evals,'past_only_meta_fit':True,'independent_blind_validation':False,'elapsed_sec':time.time()-t0}
    np.savez_compressed(P/(tag+'predictions.npz'),**pred)
    (P/(tag+'results.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print('SELECTED',selected,flush=True)

if __name__=='__main__':main()
