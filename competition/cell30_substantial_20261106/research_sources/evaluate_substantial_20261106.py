"""Larger-gain target evaluation with bounded convex conditional expert banks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import train_substantial_20261106 as run
import evaluate_joint_peak_20261106 as old
import refine_joint_peak_20261106 as old_refine
from train_temporal_fusion_20261106 import weights_for
from round33_protocol import metrics,METRICS
OUT=run.OUT;H=run.H;ORIGINS=run.ALL;PRIMARY=run.PRIMARY
DIRECT=['median_delta','mean_delta','bounded_blend','pipeline_replace']
META={f'{partition}_{prior}_{loss}':dict(partition=partition,prior=prior,loss=loss)
      for partition in ['flow','flow_clock'] for prior in ['anchor','uniform'] for loss in ['mean','minimax']}

def register():
    if (OUT/'evaluation_plan.json').exists():return
    run.joint.write(OUT/'evaluation_plan.json',dict(source_sha256=run.joint.sha(__file__),reference=run.REFERENCE_NAME,
      methods=run.METHODS,steps=run.STEPS,direct=DIRECT,meta=META,
      median_delta='Reference +0.25*clip(new median - matching reference median,+/-0.2*reference)',
      mean_delta='Reference +0.1*clip(new quantile integral - matching reference integral,+/-0.5*reference)',
      bounded_blend='Reference +0.1*clip(new median-reference,+/-0.5*reference)',
      innovation_references='Raw methods compare against previous joint300; log method compares against frozen native joint log forecast. All physical output units.',
      pipeline_replace='New quantiles replace only old joint quantiles throughout the published guard/tail/meta recipe; old learned coefficients fixed',
      expert_bank='6 teachers: median/mean innovations of3 model methods, all100 or all300-step bank. Predicted-flow/time partitions, nonnegative coefficients; per-partition teacher sums<=1 => net output remains within5% of reference.',
      meta_fit='Completed past blocks only, inverse timestamp multiplicity and2day recency; five weighted normalized risks constrained<=1+1e-7; reg1e-4',
      priors='Anchor prior shrinks weights toward0; uniform prior toward1/6 per teacher, preserving an untuned ensemble when completed teacher deltas are all0 at cold prefixes',
      practical_target='Five pooled improvements>=0.1%, MAE/RMSE together improve in>=2/3 primary windows',
      selection='Historical development data only; report ordinary five-positive and practical targets separately; no independent significance claim',
      history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))

def q_load(o,method,step):
    if o==336:
        if method=='log_joint':return np.load(OUT/f'controls/{o}/frozen_log_joint/quantiles.npy')
        return np.load(run.joint.OUT/f'controls/{o}/frozen_native32/quantiles.npy')
    pieces=[]
    for seed in run.SEEDS:
        folder=OUT/f'quantiles/{o}/{method}/step{step}/s{seed}';meta=run.joint.read(folder/'complete.json')
        assert meta['max_training_label']<o and meta['future_mutation_equal']
        assert run.joint.sha(folder/'quantiles.npy')==meta['prediction_sha256']
        assert run.joint.sha(OUT/meta['adapter']/'adapter_model.safetensors')==meta['adapter_sha256']
        pieces.append(np.load(folder/'quantiles.npy'))
    return np.mean(pieces,axis=0)

def replace_pipeline(q,o,values):
    c=np.load(old.CANDIDATE/f'predictions/{o}/joint_cells_temporal_minimax.npy')
    b=np.load(old.LORA/f'features/{o}/anchor.npy');frozen=np.load(old.OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy')[4]
    ridge=np.load(old.EXT/f'expert_predictions/{o}/ridge.npy');temporal=np.load(old.TEMP/f'predictions/{o}/full_shared_minimax.npy')
    replacement=old.core_forecast(b,q[10],frozen,ridge,temporal);x=old.tail_features(q,c,values[:o]);heads=[]
    for loss in ['mean','minimax']:
        model=run.joint.read(run.joint.OUT/f'tail_models/joint300_tailhead_{loss}/{o}.json')
        heads.append(np.maximum(c*(1+model['strength']*model['cap']*np.tanh(x@np.array(model['theta']))),1))
    correction=np.stack([replacement-c,heads[0]-c,heads[1]-c],-1);g=old_refine.partition(c,o,'flow_clock')
    xx=(correction[...,None]*g[...,None,:]).reshape(H,30,18)
    model=run.joint.read(run.REFERENCE/f'models/{run.REFERENCE_NAME}/{o}.json')
    return np.maximum(c+xx@np.array(model['theta']),1)

def objective(y,b,x,w,prior):
    y,b=y.ravel()/1e6,b.ravel()/1e6;x=x.reshape(-1,x.shape[-1])/1e6;w=w.ravel();w=w/w.sum()
    masks=[y>0,y>=.3,y>=1]
    normal=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),
       *[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    def risks(theta):
        e=b+x@theta-y;ae=np.sqrt(e*e+1e-12);rmse=np.sqrt(np.sum(w*e*e)+1e-12)
        vals=[np.sum(w*ae),rmse];ds=[w*e/ae,w*e/rmse]
        for m in masks:
            z=np.zeros_like(w);z[m]=w[m]/(w[m].sum()*y[m]);vals.append(np.sum(z*ae));ds.append(z*e/ae)
        return np.array(vals)/normal,np.stack([d@x/n for d,n in zip(ds,normal)])
    def mean(theta):
        values,jac=risks(theta);d=theta-prior
        return float(values.mean()+1e-4*np.dot(d,d)),jac.mean(0)+2e-4*d
    def mm(v):
        d=v[:-1]-prior
        return float(v[-1]+1e-4*np.dot(d,d)),np.r_[2e-4*d,1.]
    return risks,mean,mm

def main():
    register();assert run.joint.read(OUT/'execution_state.json')['status']=='predictions_complete'
    assert not (OUT/'evaluation.json').exists()
    frame,y,dates=run.joint.data();template=pd.read_csv(run.joint.OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(run.REFERENCE/f'predictions/{o}/{run.REFERENCE_NAME}.npy') for o in ORIGINS}
    oldq={o:old.q_load(o,'joint',300) for o in ORIGINS};preds={};standalone=[];qs={};bank={};audit=[];consistency=[]
    for method in run.METHODS:
        for step in run.STEPS:
            key=f'{method}{step}';single={};single_ref={}
            for policy in DIRECT:preds[key+'_'+policy]={}
            for o in ORIGINS:
                q=q_load(o,method,step);qs[method,step,o]=q
                qr=np.load(OUT/f'controls/{o}/frozen_log_joint/quantiles.npy') if method=='log_joint' else oldq[o]
                single[o]=q[10];single_ref[o]=qr[10]
                mean=np.sum(old.mass(run.joint.LEVELS)[:,None,None]*q,axis=0);mean_ref=np.sum(old.mass(run.joint.LEVELS)[:,None,None]*qr,axis=0)
                p=ref[o]
                pred=dict(median_delta=p+.25*np.clip(q[10]-qr[10],-.2*p,.2*p),
                          mean_delta=p+.1*np.clip(mean-mean_ref,-.5*p,.5*p),
                          bounded_blend=p+.1*np.clip(q[10]-p,-.5*p,.5*p),
                          pipeline_replace=replace_pipeline(q,o,y))
                for policy,value in pred.items():preds[key+'_'+policy][o]=np.maximum(value,1)
                bank[step,o,method,'median']=pred['median_delta'];bank[step,o,method,'mean']=pred['mean_delta']
                if method=='raw_long' and o in [625,861]:
                    reference=old.q_load(o,'joint',step)
                    consistency.append(dict(origin=o,step=step,max_absolute_difference=float(np.max(abs(q-reference)))))
            standalone.append(dict(model=key,**old.report(y,single,single_ref)))
    for step in run.STEPS:
        for name,spec in META.items():
            model_name=f'bank{step}_{name}';preds[model_name]={};xs={}
            ng=3 if spec['partition']=='flow' else 6
            linear=np.zeros((ng,6*ng))
            for g in range(ng):linear[g,g::ng]=1
            prior=np.zeros(6*ng) if spec['prior']=='anchor' else np.full(6*ng,1/6)
            for o in ORIGINS:
                corr=np.stack([bank[step,o,m,kind]-ref[o] for m in run.METHODS for kind in ['median','mean']],-1)
                gates=old_refine.partition(ref[o],o,spec['partition'])
                xs[o]=(corr[...,None]*gates[...,None,:]).reshape(H,30,-1)
                past=[s for s in ORIGINS if s+H<=o];theta=prior.copy();info=dict(cold=True)
                if past:
                    w,_=weights_for(o,past);yy=np.concatenate([y[s:s+H] for s in past]);b=np.concatenate([ref[s] for s in past]);x=np.concatenate([xs[s] for s in past])
                    risk,mean_loss,mm=objective(yy,b,x,w,prior)
                    if spec['loss']=='mean':
                        constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1]),dict(type='ineq',fun=lambda t:1-linear@t,jac=lambda t:-linear)]
                        fit=minimize(mean_loss,np.zeros_like(theta),jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),constraints=constraints,options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                    else:
                        constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:1-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(ng)])]
                        fit=minimize(mm,np.r_[np.zeros_like(theta),1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],constraints=constraints,options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                    fallback=not np.isfinite(candidate).all() or max(risk(candidate)[0])>1.000001 or max(linear@candidate)>1.000001
                    theta=np.zeros_like(theta) if fallback else candidate
                    info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risk(theta)[0].tolist(),message=str(fit.message))
                p=np.maximum(ref[o]+xs[o]@theta,1);preds[model_name][o]=p
                run.joint.write(OUT/f'meta_models/{model_name}/{o}.json',dict(origin=o,prior_origins=past,max_label=max(past)+H-1 if past else None,theta=theta.tolist(),teacher_order=[m+'_'+k for m in run.METHODS for k in ['median','mean']],**info))
                np.testing.assert_allclose(p,np.maximum(ref[o]+xs[o]@np.array(run.joint.read(OUT/f'meta_models/{model_name}/{o}.json')['theta']),1),rtol=0,atol=0)
                assert np.max(abs(p-ref[o])/ref[o])<=.05+1e-7
                audit.append(dict(origin=o,model=model_name,prior_origins=past,**info))
    rows=[dict(model=name,**old.report(y,p,ref)) for name,p in preds.items()]
    for row in rows:row['practical_target_passed']=bool(row['gate_passed'] and min(row['gains_pct'].values())>=.1)
    for name,p in preds.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_SUBSTANTIAL_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
        check=pd.read_csv(path);assert check.shape==(289,31) and list(check)==list(template) and check.iloc[:,0].equals(template.iloc[:,0]) and np.isfinite(check.iloc[:,1:]).all().all()
    result=dict(status='complete',variants=rows,standalone=standalone,early_context_consistency=consistency,audit=audit,
       practical_target_passed=[r['model'] for r in rows if r['practical_target_passed']],ordinary_gate_passed=[r['model'] for r in rows if r['gate_passed']],
       history_previously_explored=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    run.joint.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(practical_target_passed=result['practical_target_passed'],ordinary_gate_passed=result['ordinary_gate_passed'],
      rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False))

if __name__=='__main__':
    if '--register' in sys.argv:register()
    else:main()
