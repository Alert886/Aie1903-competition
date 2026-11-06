"""Absolute-weighted risk expert plus the predeclared neural convex bank."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_substantial_20261106 as ev
from train_temporal_fusion_20261106 import weights_for
ABS=BASE/'work/cell30_absolute_risk_training_20261106_v2';OUT=ABS/'bank_evaluation';H=ev.H;ORIGINS=ev.ORIGINS;PRIMARY=ev.PRIMARY
def absolute_q(o,step):
    if o==336:return ev.old.q_load(o,'joint',300)
    pieces=[]
    for seed in ev.run.SEEDS:
        folder=ABS/f'quantiles/{o}/raw_risk_absolute/step{step}/s{seed}';meta=ev.run.joint.read(folder/'complete.json')
        assert meta['max_training_label']<o and meta['future_mutation_equal']
        assert ev.run.joint.sha(folder/'quantiles.npy')==meta['prediction_sha256'] and ev.run.joint.sha(ABS/meta['adapter']/'adapter_model.safetensors')==meta['adapter_sha256']
        pieces.append(np.load(folder/'quantiles.npy'))
    return np.mean(pieces,axis=0)
def main():
    assert not (OUT/'plan.json').exists()
    ev.run.joint.write(OUT/'plan.json',dict(source_sha256=ev.run.joint.sha(__file__),reference=ev.run.REFERENCE_NAME,primary=PRIMARY,
      added_teacher='Raw joint LoRA with absolute-focused risk weights25/40/10/10/15% and sorted median alignment',
      bank='8 teachers:4 model methods x median/mean innovation; same5% bounds, convex per flow/clock partition, priors and objectives as previous bank',
      practical_target='All five pooled error reductions>=0.1%, absolute errors>=2/3 windows',
      capacity_diagnostic='If needed, fit a noncausal oracle on all primary labels ONLY to measure family capacity; not validation, not selected, no submission CSV',
      post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    assert ev.run.joint.read(ABS/'execution_state.json')['status']=='predictions_complete'
    frame,y,dates=ev.run.joint.data();template=pd.read_csv(ev.run.joint.OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(ev.run.REFERENCE/f'predictions/{o}/{ev.run.REFERENCE_NAME}.npy') for o in ORIGINS}
    predictions={};bank={};audit=[];source_order=[m+'_'+k for m in ev.run.METHODS for k in ['median','mean']]+['absolute_median','absolute_mean']
    for step in ev.run.STEPS:
        for o in ORIGINS:
            pieces=[np.load(ev.OUT/f'predictions/{o}/{m}{step}_{kind}_delta.npy') for m in ev.run.METHODS for kind in ['median','mean']]
            q=absolute_q(o,step);qr=ev.old.q_load(o,'joint',300);b=ref[o]
            qm=np.sum(ev.old.mass(ev.run.joint.LEVELS)[:,None,None]*q,axis=0);qrm=np.sum(ev.old.mass(ev.run.joint.LEVELS)[:,None,None]*qr,axis=0)
            absolute=dict(median_delta=b+.25*np.clip(q[10]-qr[10],-.2*b,.2*b),mean_delta=b+.1*np.clip(qm-qrm,-.5*b,.5*b),
               bounded_blend=b+.1*np.clip(q[10]-b,-.5*b,.5*b),pipeline_replace=ev.replace_pipeline(q,o,y))
            for label,p in absolute.items():predictions.setdefault(f'absolute{step}_{label}',{})[o]=np.maximum(p,1)
            pieces += [absolute['median_delta'],absolute['mean_delta']]
            bank[step,o]=np.stack([p-b for p in pieces],-1)
        for partition in ['flow','flow_clock']:
            ng=3 if partition=='flow' else 6;xs={};linear=np.zeros((ng,8*ng))
            for g in range(ng):linear[g,g::ng]=1
            for o in ORIGINS:
                gates=ev.old_refine.partition(ref[o],o,partition);xs[o]=(bank[step,o][...,None]*gates[...,None,:]).reshape(H,30,-1)
            for ptype in ['anchor','uniform']:
                center=np.zeros(8*ng) if ptype=='anchor' else np.full(8*ng,1/8)
                for loss in ['mean','minimax']:
                    name=f'bank8_{step}_{partition}_{ptype}_{loss}';predictions[name]={}
                    for o in ORIGINS:
                        prior=[s for s in ORIGINS if s+H<=o];theta=center.copy();info=dict(cold=True)
                        if prior:
                            w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xs[s] for s in prior]);risk,mean,mm=ev.objective(yy,b,x,w,center)
                            if loss=='mean':
                                fit=minimize(mean,np.zeros_like(theta),jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1]),dict(type='ineq',fun=lambda t:1-linear@t,jac=lambda t:-linear)],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                            else:
                                fit=minimize(mm,np.r_[np.zeros_like(theta),1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:1-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(ng)])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                            fallback=not np.isfinite(candidate).all() or max(risk(candidate)[0])>1.000001 or max(linear@candidate)>1.000001
                            theta=np.zeros_like(theta) if fallback else candidate
                            info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risk(theta)[0].tolist())
                        predictions[name][o]=np.maximum(ref[o]+xs[o]@theta,1)
                        ev.run.joint.write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior_origins=prior,max_label=max(prior)+H-1 if prior else None,teacher_order=source_order,theta=theta.tolist(),**info));audit.append(dict(origin=o,model=name,prior_origins=prior,**info))
            # Capacity only: a convex oracle sees ALL primary labels, which is prohibited for historical forecasts.
            if step==300 and partition=='flow_clock':
                yy=np.concatenate([y[s:s+H] for s in PRIMARY]);b=np.concatenate([ref[s] for s in PRIMARY]);x=np.concatenate([xs[s] for s in PRIMARY]);w=np.ones_like(b)
                risk,mean,mm=ev.objective(yy,b,x,w,np.zeros(x.shape[-1]))
                def cost(v):return float(v[-1]),np.r_[np.zeros(len(v)-1),1.]
                fit=minimize(cost,np.r_[np.zeros(x.shape[-1]),1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*x.shape[-1]+[(.5,1.000001)],
                    constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:1-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(ng)])],options=dict(maxiter=500,ftol=1e-12))
                ev.run.joint.write(OUT/'capacity_diagnostic_only.json',dict(not_a_validation_result=True,not_a_submission_model=True,used_for_model_selection=False,
                  data='All3 primary true-label windows used for fitting, including future labels relative to earliest windows; oracle only',
                  success=bool(fit.success),risk_ratios=risk(fit.x[:-1])[0].tolist(),best_worst_in_sample_gain_pct=float(100*(1-max(risk(fit.x[:-1])[0])))))
    rows=[dict(model=name,**ev.old.report(y,p,ref)) for name,p in predictions.items()]
    for row in rows:row['practical_target_passed']=bool(row['gate_passed'] and min(row['gains_pct'].values())>=.1)
    for name,p in predictions.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_ABSOLUTE_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,audit=audit,practical_target_passed=[r['model'] for r in rows if r['practical_target_passed']],ordinary_gate_passed=[r['model'] for r in rows if r['gate_passed']],
      post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    ev.run.joint.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(practical_target_passed=result['practical_target_passed'],ordinary_gate_passed=result['ordinary_gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows],capacity_diagnostic_only=ev.run.joint.read(OUT/'capacity_diagnostic_only.json')),ensure_ascii=False))
if __name__=='__main__':main()
