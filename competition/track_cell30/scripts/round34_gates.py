"""Pinned new experts + cross-cell conditional gates, with purged chronological fitting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from round33_protocol import ROOT,ALL,OUTER,H,METRICS,data,anchor,anti,metrics,evaluate,mature_origins,select,write,read,sha,assert_separate
from scipy.special import softmax
from scipy.optimize import minimize
import numpy as np
import csv

OUT=ROOT.parent/'round34_cell30_experts_20261103'
MODEL_NAMES=['timestral','t0gamma']
RECIPES=['raw_joint_clock','log_joint_clock','raw_uni_clock']

def point_decisions(q,levels):
    assert q.shape==(len(levels),289,30) and np.isfinite(q).all()
    i=int(np.argmin(abs(levels-.5)));assert abs(levels[i]-.5)<1e-7
    lev=np.r_[0,levels,1];vals=np.concatenate([q[:1],q,q[-1:]])
    mean=np.sum((vals[:-1]+vals[1:])*.5*np.diff(lev)[:,None,None],axis=0)
    return {'median':q[i],'integral':mean,'half':.5*(q[i]+mean)}

def load_pool():
    base=anchor();pool={'early_rebuilt':base,'anti_overfit':anti()}
    for label,folder in [('round11',ROOT.parent/'round11_cell30_20261102/selected'),
                         ('round30',ROOT.parent/'round30_cell30_dual_20261103/decisions/timesfm_log_mae0.25_mix0.25')]:
        pool[label]={o:np.load(folder/f'prediction_{o}.npy') for o in ALL}
    experts={o:[] for o in ALL};raw={}
    for model in MODEL_NAMES:
        for recipe in RECIPES:
            name=model+'_'+recipe
            decisions={}
            for o in ALL:
                folder=OUT/f'foundation/{model}/{recipe}/{o}'
                meta=read(folder/'complete.json');q=np.load(folder/'quantiles.npy')
                decisions[o]=point_decisions(q,np.array(meta['levels']))
                experts[o].append(decisions[o]['half'])
            for decision in ['median','integral','half']:
                raw[name+'_'+decision]={o:decisions[o][decision] for o in ALL}
                for amount in [.25,.5]:
                    pool[f'{name}_{decision}_a{amount}']={o:base[o]+amount*(decisions[o][decision]-base[o]) for o in ALL}
    for o in ALL:
        with np.load(ROOT.parent/f'round25_cell30_20261103/prepared/{o}.npz') as z:
            for j in range(5):experts[o].append(z['p'][...,j])
        experts[o]=np.stack(experts[o],-1)
    return base,pool,experts,raw

def features(prefix,o,b,ex,nonlinear=False):
    prefix=np.ascontiguousarray(prefix);assert len(prefix)==o
    mean=np.maximum(prefix.mean(0),1);recent=prefix[-24:].mean(0);previous=prefix[-312:-288].mean(0)
    vol=prefix[-288:].std(0)/mean;drift=np.log((recent+1)/(previous+1))
    clock=(o+np.arange(H)-2)*2*np.pi/288
    tile=lambda v:np.broadcast_to(v,b.shape)
    xs=[np.ones_like(b),np.log1p(b/mean),tile(drift),tile(vol),tile(np.arange(H)[:,None]/288),
        tile(np.sin(clock)[:,None]),tile(np.cos(clock)[:,None]),
        np.std(np.log1p(ex),axis=-1),tile((recent/mean).clip(0,5)),
        tile(drift)*np.exp(-np.arange(H)[:,None]/72)]
    x=np.stack(xs,-1).clip(-4,4)
    if nonlinear:
        rng=np.random.default_rng(42);projection=rng.normal(size=(x.shape[-1],16))/np.sqrt(x.shape[-1])
        x=np.concatenate([x,np.tanh(x@projection)],-1)
    return x

def directions(b,ex):
    # Baseline direction 0, plus expert directions, with an unconditional 25% change cap.
    return np.concatenate([np.zeros((*b.shape,1)),.25*np.clip(ex-b[...,None],-b[...,None],b[...,None])],-1)/1e6

def risk(y,p):
    return np.array([np.mean(abs(y-p)),np.sqrt(np.mean((y-p)**2))])

def fit_one(y,b,x,delta,method):
    n,k=delta.shape;prior=np.r_[.8,np.full(k-1,.2/(k-1))]
    scale=risk(y,b).clip(1e-8);D=x.shape[-1]
    if method=='shrunk_historical_risk':
        costs=np.array([np.mean(risk(y,b+delta[:,j])/scale) for j in range(k)])
        weights=softmax(np.log(prior)-10*(costs-1))
        estimate=b+delta@weights;accepted=bool(np.all(risk(y,estimate)<=scale))
        return dict(weights=(weights if accepted else np.eye(k)[0]).tolist(),accepted=accepted,costs=costs.tolist())
    def objective(v):
        theta=v.reshape(D,k);w=softmax(np.log(prior)[None]+x@theta,axis=1)
        correction=(w*delta).sum(1);e=b+correction-y
        sm=np.sqrt(e*e+(.01*scale[0])**2);rms=np.sqrt(np.mean(e*e)+1e-16)
        value=.5*(sm.mean()/scale[0]+rms/scale[1])+.1*np.sum(theta*theta)
        dp=.5*(e/sm/scale[0]+e/(rms*scale[1]))/n
        grad=x.T@(dp[:,None]*w*(delta-correction[:,None]))+.2*theta
        return value,grad.ravel()
    fit=minimize(objective,np.zeros(D*k),method='L-BFGS-B',jac=True,options={'maxiter':100,'ftol':1e-10})
    theta=fit.x.reshape(D,k);w=softmax(np.log(prior)[None]+x@theta,axis=1)
    estimate=b+(w*delta).sum(1)
    accepted=bool(fit.success and np.isfinite(theta).all() and np.all(risk(y,estimate)<=scale))
    return dict(theta=theta.tolist(),prior=prior.tolist(),accepted=accepted,solver_success=bool(fit.success),
                message=str(fit.message),training_ratios=(risk(y,estimate)/scale).tolist())

def predict_one(b,x,delta,model):
    if not model['accepted']:return b.copy()
    if 'weights' in model:w=np.array(model['weights'])
    else:w=softmax(np.log(model['prior'])[None]+x@np.array(model['theta']),axis=1)
    return b+(w*delta).sum(-1)

def gate_at(y,o,base,experts,method):
    mature=mature_origins(o)
    if not mature:return base[o].copy(),dict(origin=o,training_origins=[],cold_start=True)
    assert_separate(mature,[o]);nonlinear=method=='nonlinear_fixed_features_gate'
    yy=np.concatenate([y[s:s+H] for s in mature])/1e6
    bb=np.concatenate([base[s] for s in mature])/1e6
    xx=np.concatenate([features(y[:s],s,base[s],experts[s],nonlinear) for s in mature])
    dd=np.concatenate([directions(base[s],experts[s]) for s in mature])
    xf=features(y[:o],o,base[o],experts[o],nonlinear);df=directions(base[o],experts[o])
    pred=base[o].copy();records=[]
    for fold in range(5):
        validation=np.arange(30)%5==fold;training=~validation
        x=xx[:,training].reshape(-1,xx.shape[-1]);delta=dd[:,training].reshape(-1,dd.shape[-1])
        model=fit_one(yy[:,training].ravel(),bb[:,training].ravel(),x,delta,method)
        new=predict_one((base[o][:,validation]/1e6).ravel(),xf[:,validation].reshape(-1,xf.shape[-1]),
                        df[:,validation].reshape(-1,df.shape[-1]),model)
        pred[:,validation]=new.reshape(H,validation.sum())*1e6
        records.append(dict(excluded_cells=np.flatnonzero(validation).tolist(),model=model))
    assert np.isfinite(pred).all() and (pred>=0).all()
    assert np.max(abs(pred-base[o])/np.maximum(base[o],1e-8))<=.25+1e-10
    return pred,dict(origin=o,training_origins=mature,last_label=max(mature)+H-1,groups=records)

def main():
    y,_,_=data();base,pool,ex,raw=load_pool()
    plan=read(OUT/'plan.json');models=[]
    for method in plan['gates']:
        ps={};records=[]
        for o in ALL:
            ps[o],rec=gate_at(y,o,base,ex,method);records.append(rec)
            folder=OUT/'gates'/method;folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/f'prediction_{o}.npy',ps[o]);write(folder/f'model_{o}.json',rec)
        pool[method]=ps;models.append(dict(name=method,records=records));print('GATE_COMPLETE',method,flush=True)
    selected={};choices=[]
    for o in ALL:
        name,rec=select(o,y,pool,base,allow_cold_start_ties=True)
        selected[o]=pool[name][o];choices.append(rec)
        folder=OUT/'forward_selected';folder.mkdir(exist_ok=True);np.save(folder/f'prediction_{o}.npy',selected[o])
    rows=[]
    for name,ps in list(pool.items())+list(raw.items())+[('forward_selected',selected)]:
        rows.append(dict(name=name,role='primary_policy' if name=='forward_selected' else 'exploratory_not_outer_selected',
            vs_primary=evaluate(y,ps,base),vs_anti=evaluate(y,ps,pool['anti_overfit'])))
    primary=rows[-1]
    write(OUT/'results.json',dict(rows=rows,selections=choices,models=models,primary=primary,
        source={n:sha(ROOT/n) for n in ['round34_gates.py','round33_protocol.py']},
        plan_sha256=sha(OUT/'plan.json'),automatic_submission=False,
        qualification=bool(primary['vs_primary']['reaches_5pct_historical'] and
                           all(primary['vs_anti']['pooled_gains'][k]>=0 for k in METRICS[:2]))))
    table=[]
    for r in rows:
        g=r['vs_primary']['pooled_gains'];a=r['vs_anti']['pooled_gains']
        table.append(dict(name=r['name'],role=r['role'],MAE_gain=g['MAE'],RMSE_gain=g['RMSE'],
            both_improved_windows=r['vs_primary']['both_metric_fold_wins'],MAE_vs_anti=a['MAE'],RMSE_vs_anti=a['RMSE']))
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print('DESCRIPTIVE_TOP',sorted(table,key=lambda x:min(x['MAE_gain'],x['RMSE_gain']),reverse=True)[:8],flush=True)
    print('SELECTED',[(r['origin'],r['selected']) for r in choices],flush=True)
    print('POLICY',primary['vs_primary']['pooled_gains'],flush=True)

if __name__=='__main__':main()
