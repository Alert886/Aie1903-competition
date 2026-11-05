"""Two-stage burst probability/severity models and causal convex fusion."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_substantial_20261106 as ev
from train_temporal_fusion_20261106 import weights_for
OUT=ev.OUT/'event_mixture_v1';ORIGINS=ev.ORIGINS;PRIMARY=ev.PRIMARY;H=ev.H
PARAMS=dict(num_leaves=7,max_depth=3,min_data_in_leaf=256,learning_rate=.03,lambda_l2=30.,verbosity=-1,
            seed=1903,num_threads=4,deterministic=True,force_col_wise=True,feature_pre_filter=False)

def features(values,o,b,qs):
    past=values[:o].copy();shape=b.shape;broadcast=lambda a:np.broadcast_to(a,shape)
    phase=(o+np.arange(H)-2)*2*np.pi/288
    prev=past[o-288+np.arange(H)%288]
    median=np.maximum(np.median(past[-288:],axis=0),1);freq=(past[-288:]>2*median).mean(0)
    fields=[broadcast(np.arange(30)[None,:]),np.log1p(b),np.clip(np.log((prev+1)/(b+1)),-3,3),
      np.clip(np.log((broadcast(past[-12:].mean(0)[None,:])+1)/(b+1)),-3,3),broadcast(freq[None,:]),
      broadcast(np.sin(phase)[:,None]),broadcast(np.cos(phase)[:,None]),broadcast((np.arange(H)/288)[:,None])]
    w=ev.old.mass(ev.run.joint.LEVELS)
    for method in ev.run.METHODS:
        q=qs[method]
        fields += [np.clip((q[10]-b)/b,-2,2),np.clip((q[-1]-q[10])/b,0,10),
                   np.sum(w[:,None,None]*(q>2*b),axis=0),np.sum(w[:,None,None]*(q>=1e6),axis=0)]
    x=np.stack(fields,-1);assert x.shape==(H,30,20) and np.isfinite(x).all()
    return x

def boost(x,y,w,objective,rounds=128,amp=False):
    params=dict(PARAMS,objective=objective)
    if amp:params.update(min_data_in_leaf=32,lambda_l2=100.)
    return lgb.train(params,lgb.Dataset(x,label=y,weight=w,categorical_feature=[0],free_raw_data=False),num_boost_round=rounds)

def main():
    assert not (OUT/'plan.json').exists()
    ev.run.joint.write(OUT/'plan.json',dict(source_sha256=ev.run.joint.sha(__file__),reference=ev.run.REFERENCE_NAME,primary=PRIMARY,
      event='Observed future y>2*reference forecast, used ONLY as training labels from fully completed past forecast blocks',
      features='20 causal fields: cell id, current reference, observed previous-day values/momentum/burst rate, clock/horizon, three newly trained models median/tail/probability features',
      model='Natural-frequency binary LightGBM, probability0.5 model+0.5 smoothed per-cell past frequency; positive-excess severity model; non-event mean and median models; predicted mixture bounded+/-10% reference',
      params=PARAMS,probability_rounds=128,severity_rounds=64,non_event_rounds=128,
      meta='4 teachers: previous neural-bank mean/minimax plus event mixture mean/median; predicted flow/clock convex weights; anchor/uniform prior; mean/minimax objectives, same completed past labels only',
      practical_target='All five pooled errors>=0.1% reduction against latest published candidate and>=2/3 absolute-error windows',
      post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    frame,y,dates=ev.run.joint.data();template=pd.read_csv(ev.run.joint.OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(ev.run.REFERENCE/f'predictions/{o}/{ev.run.REFERENCE_NAME}.npy') for o in ORIGINS}
    xs={};audit=[];teachers={label:{} for label in ['event_mean','event_median','bank_mean','bank_minimax']}
    for o in ORIGINS:
        qs={m:ev.q_load(o,m,300) for m in ev.run.METHODS};xs[o]=features(y,o,ref[o],qs)
        changed=y.copy();changed[o:]=1e12;np.testing.assert_array_equal(xs[o],features(changed,o,ref[o],qs))
        teachers['bank_mean'][o]=np.load(ev.OUT/f'predictions/{o}/bank300_flow_uniform_mean.npy')
        teachers['bank_minimax'][o]=np.load(ev.OUT/f'predictions/{o}/bank300_flow_uniform_minimax.npy')
        prior=[s for s in ORIGINS if s+H<=o]
        if not prior:
            teachers['event_mean'][o]=ref[o].copy();teachers['event_median'][o]=ref[o].copy();continue
        w,_=weights_for(o,prior);w=w.ravel();x=np.concatenate([xs[s] for s in prior]).reshape(-1,20)
        truth=np.concatenate([y[s:s+H] for s in prior]).ravel();b=np.concatenate([ref[s] for s in prior]).ravel()
        ratio=(truth-b)/b;label=(ratio>1).astype(float);cells=x[:,0].astype(int);w=w/w.mean()
        folder=OUT/f'models/{o}';folder.mkdir(parents=True,exist_ok=True)
        models={};probmodel=None
        if label.min()!=label.max():
            probmodel=boost(x,label,w,'binary');models['probability']=probmodel
            probability=probmodel.predict(xs[o].reshape(-1,20)).reshape(H,30)
        else:probability=np.full((H,30),np.average(label,weights=w))
        globalp=np.average(label,weights=w);cellp=[];cellamp=[];event=label>0;globalamp=float(np.average(np.clip(ratio[event],1,6),weights=w[event])) if event.any() else 1.
        for cell in range(30):
            sel=cells==cell;weight=w[sel];cellp.append(float((np.dot(weight,label[sel])+256*globalp)/(weight.sum()+256)))
            esel=sel&event;cellamp.append(float((np.dot(w[esel],np.clip(ratio[esel],1,6))+32*globalamp)/(w[esel].sum()+32)))
        probability=.5*probability+.5*np.array(cellp)[None,:]
        if event.sum()>=128:
            model=boost(x[event],np.clip(ratio[event],1,6),w[event],'regression',rounds=64,amp=True);models['severity']=model
            amplitude=np.clip(model.predict(xs[o].reshape(-1,20)).reshape(H,30),1,6)
        else:amplitude=np.broadcast_to(np.array(cellamp)[None,:],(H,30)).copy()
        for name,objective in [('event_mean','regression'),('event_median','regression_l1')]:
            model=boost(x[~event],np.clip(ratio[~event],-1,1),w[~event],objective);models[name]=model
            ordinary=np.clip(model.predict(xs[o].reshape(-1,20)).reshape(H,30),-1,1)
            expected=(1-probability)*ordinary+probability*amplitude
            teachers[name][o]=np.maximum(ref[o]*(1+np.clip(expected,-.1,.1)),1)
        replay={}
        for name,model in models.items():
            path=folder/(name+'.txt');model.save_model(str(path));reloaded=lgb.Booster(model_file=str(path))
            original=model.predict(xs[o].reshape(-1,20));restored=reloaded.predict(xs[o].reshape(-1,20));np.testing.assert_array_equal(original,restored);replay[name]=0
        ev.run.joint.write(folder/'provenance.json',dict(origin=o,prior=prior,max_training_label=max(prior)+H-1,events=int(event.sum()),rows=len(label),
           event_rate=float(globalp),cell_probability=cellp,cell_severity=cellamp,reload_differences=replay,future_feature_mutation_equal=True))
        audit.append(dict(origin=o,prior=prior,max_training_label=max(prior)+H-1,events=int(event.sum()),rows=len(label),event_rate=float(globalp)))
    preds={name:values for name,values in teachers.items()};meta_audit=[]
    for partition in ['flow','flow_clock']:
        ng=3 if partition=='flow' else 6;linear=np.zeros((ng,4*ng))
        for g in range(ng):linear[g,g::ng]=1
        designs={}
        for o in ORIGINS:
            corr=np.stack([teachers[name][o]-ref[o] for name in teachers],-1);g=ev.old_refine.partition(ref[o],o,partition)
            designs[o]=(corr[...,None]*g[...,None,:]).reshape(H,30,-1)
        for prior_type in ['anchor','uniform']:
            center=np.zeros(4*ng) if prior_type=='anchor' else np.full(4*ng,.25)
            for loss in ['mean','minimax']:
                name=f'event_bank_{partition}_{prior_type}_{loss}';preds[name]={}
                for o in ORIGINS:
                    prior=[s for s in ORIGINS if s+H<=o];theta=center.copy();info=dict(cold=True)
                    if prior:
                        w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([ref[s] for s in prior]);x=np.concatenate([designs[s] for s in prior])
                        risks,mean,mm=ev.objective(yy,b,x,w,center)
                        if loss=='mean':
                            fit=minimize(mean,np.zeros_like(theta),jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),constraints=[dict(type='ineq',fun=lambda t:1.0000001-risks(t)[0],jac=lambda t:-risks(t)[1]),dict(type='ineq',fun=lambda t:1-linear@t,jac=lambda t:-linear)],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                        else:
                            fit=minimize(mm,np.r_[np.zeros_like(theta),1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],constraints=[dict(type='ineq',fun=lambda v:v[-1]-risks(v[:-1])[0],jac=lambda v:np.c_[-risks(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:1-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(ng)])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                        fallback=not np.isfinite(candidate).all() or max(risks(candidate)[0])>1.000001 or max(linear@candidate)>1.000001
                        theta=np.zeros_like(theta) if fallback else candidate
                        info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risks(theta)[0].tolist())
                    preds[name][o]=np.maximum(ref[o]+designs[o]@theta,1)
                    ev.run.joint.write(OUT/f'meta_models/{name}/{o}.json',dict(origin=o,prior=prior,max_label=max(prior)+H-1 if prior else None,theta=theta.tolist(),teacher_order=list(teachers),**info))
                    meta_audit.append(dict(origin=o,model=name,prior=prior,**info))
    rows=[dict(model=name,**ev.old.report(y,values,ref)) for name,values in preds.items()]
    for row in rows:row['practical_target_passed']=bool(row['gate_passed'] and min(row['gains_pct'].values())>=.1)
    for name,values in preds.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,values[o])
        table=template.copy();table.iloc[:,1:]=values[1728];path=OUT/f'submissions/CELL30_EVENT_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,audit=audit,meta_audit=meta_audit,
        practical_target_passed=[r['model'] for r in rows if r['practical_target_passed']],ordinary_gate_passed=[r['model'] for r in rows if r['gate_passed']],
        post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    ev.run.joint.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(practical_target_passed=result['practical_target_passed'],ordinary_gate_passed=result['ordinary_gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False))
if __name__=='__main__':main()
