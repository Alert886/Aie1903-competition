"""One declared trust-radius ablation:10% versus existing5% update bound."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_substantial_20261106 as ev
import evaluate_absolute_bank_20261106 as ab
from train_temporal_fusion_20261106 import weights_for
OUT=ab.OUT/'amplitude10_v1';H=ev.H;ORIGINS=ev.ORIGINS;PRIMARY=ev.PRIMARY
ORDER=[m+'_'+k for m in ev.run.METHODS for k in ['median','mean']]+['absolute_median','absolute_mean']
def main():
    assert not (OUT/'plan.json').exists()
    ev.run.joint.write(OUT/'plan.json',dict(source_sha256=ev.run.joint.sha(__file__),primary=PRIMARY,
      change='One trust-radius ablation. Same8 teacher deltas, same past-only fitting, uniform prior. Per-regime weight sum upper bound1->2 and individual coefficient upper bound1->2, allowing at most10% update instead of5%.',
      recipes=['flow_mean','flow_minimax','flow_clock_mean','flow_clock_minimax'],
      constraints='Five weighted completed-past risks<=reference plus numerical tolerance. Same disjoint primary development windows.',
      practical_target='All five pooled reductions>=0.1% against latest published candidate andabsolute errors2/3 windows',
      post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    frame,y,dates=ev.run.joint.data();template=pd.read_csv(ev.run.joint.OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(ev.run.REFERENCE/f'predictions/{o}/{ev.run.REFERENCE_NAME}.npy') for o in ORIGINS}
    deltas={}
    for o in ORIGINS:
        values=[np.load(ev.OUT/f'predictions/{o}/{m}300_{k}_delta.npy') for m in ev.run.METHODS for k in ['median','mean']]
        values += [np.load(ab.OUT/f'predictions/{o}/absolute300_{k}_delta.npy') for k in ['median','mean']]
        deltas[o]=np.stack([p-ref[o] for p in values],-1)
    predictions={};audit=[]
    for partition in ['flow','flow_clock']:
        ng=3 if partition=='flow' else 6;linear=np.zeros((ng,8*ng));xs={}
        for g in range(ng):linear[g,g::ng]=1
        for o in ORIGINS:xs[o]=(deltas[o][...,None]*ev.old_refine.partition(ref[o],o,partition)[...,None,:]).reshape(H,30,-1)
        center=np.full(8*ng,1/8)
        for loss in ['mean','minimax']:
            name=f'amplitude10_{partition}_{loss}';predictions[name]={}
            for o in ORIGINS:
                prior=[s for s in ORIGINS if s+H<=o];theta=center.copy();info=dict(cold=True)
                if prior:
                    w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xs[s] for s in prior]);risk,mean,mm=ev.objective(yy,b,x,w,center)
                    if loss=='mean':
                        fit=minimize(mean,np.zeros_like(theta),jac=True,method='SLSQP',bounds=[(0,2)]*len(theta),constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1]),dict(type='ineq',fun=lambda t:2-linear@t,jac=lambda t:-linear)],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                    else:
                        fit=minimize(mm,np.r_[np.zeros_like(theta),1.0000001],jac=True,method='SLSQP',bounds=[(0,2)]*len(theta)+[(.5,1.0000001)],constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:2-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(ng)])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                    fallback=not np.isfinite(candidate).all() or max(risk(candidate)[0])>1.000001 or max(linear@candidate)>2.000001
                    theta=np.zeros_like(theta) if fallback else candidate;info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risk(theta)[0].tolist())
                p=np.maximum(ref[o]+xs[o]@theta,1);predictions[name][o]=p
                assert np.max(abs(p-ref[o])/ref[o])<=.1+1e-7
                ev.run.joint.write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior_origins=prior,max_label=max(prior)+H-1 if prior else None,theta=theta.tolist(),teacher_order=ORDER,sum_bound=2,**info));audit.append(dict(origin=o,model=name,prior_origins=prior,**info))
    rows=[dict(model=name,**ev.old.report(y,p,ref)) for name,p in predictions.items()]
    for row in rows:row['practical_target_passed']=bool(row['gate_passed'] and min(row['gains_pct'].values())>=.1)
    for name,p in predictions.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_AMPLITUDE10_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,audit=audit,practical_target_passed=[r['model'] for r in rows if r['practical_target_passed']],ordinary_gate_passed=[r['model'] for r in rows if r['gate_passed']],
      post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    ev.run.joint.write(OUT/'evaluation.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
