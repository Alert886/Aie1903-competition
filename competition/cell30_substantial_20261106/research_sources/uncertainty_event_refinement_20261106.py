"""Condition event experts on observed volatility, retaining a neural prior."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_substantial_20261106 as ev
import event_mixture_substantial_20261106 as events
from train_temporal_fusion_20261106 import weights_for
OUT=events.OUT/'uncertainty_refinement_v1';H=ev.H;ORIGINS=ev.ORIGINS;PRIMARY=ev.PRIMARY
TEACHERS=['event_mean','event_median','bank_mean','bank_minimax']
def volatility_gates(prefix):
    residual=prefix[288:]-prefix[:-288]
    energy=np.mean(residual*residual,axis=0)
    order=np.argsort(np.argsort(energy,kind='stable'),kind='stable')/29
    high=np.clip((order-.5)/.4,0,1)
    return high,energy
def fit(yy,b,x,w,center,linear,loss):
    risk,mean,mm=ev.objective(yy,b,x,w,center);theta=np.zeros(len(center))
    if loss=='mean':
        constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1]),dict(type='ineq',fun=lambda t:1-linear@t,jac=lambda t:-linear)]
        result=minimize(mean,theta,jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),constraints=constraints,options=dict(maxiter=350,ftol=1e-12));candidate=result.x
    else:
        constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)]),dict(type='ineq',fun=lambda v:1-linear@v[:-1],jac=lambda v:np.c_[-linear,np.zeros(len(linear))])]
        result=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],constraints=constraints,options=dict(maxiter=350,ftol=1e-12));candidate=result.x[:-1]
    fallback=not np.isfinite(candidate).all() or max(risk(candidate)[0])>1.000001 or max(linear@candidate)>1.000001
    return (theta if fallback else candidate),dict(success=bool(result.success),fallback=bool(fallback),training_risk_ratios=risk(theta if fallback else candidate)[0].tolist())
def main():
    assert not (OUT/'plan.json').exists()
    ev.run.joint.write(OUT/'plan.json',dict(source_sha256=ev.run.joint.sha(__file__),teachers=TEACHERS,primary=PRIMARY,
      partitions=['flow_volatility','flow_clock_volatility'],volatility='Rank of observed prefix seasonal-lag squared errors per cell, soft top-half gate, computed without forecast labels',
      prior='0.5 bank_mean+0.5 bank_minimax, zero event prior; paired anchor-zero prior',loss=['mean','minimax'],
      fitting='Fully completed past forecasts, weights/inverse multiplicity, five risk constraints, per-partition convex sums<=1',
      practical_target='All five error reductions>=0.1% and2/3 absolute windows',post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    frame,y,dates=ev.run.joint.data();ref={o:np.load(ev.run.REFERENCE/f'predictions/{o}/{ev.run.REFERENCE_NAME}.npy') for o in ORIGINS}
    teachers={name:{o:np.load(events.OUT/f'predictions/{o}/{name}.npy') for o in ORIGINS} for name in TEACHERS}
    predictions={};audit=[]
    for partition in ['flow_volatility','flow_clock_volatility']:
        ng=6 if partition=='flow_volatility' else 12;xs={};linear=np.zeros((ng,4*ng))
        for j in range(ng):linear[j,j::ng]=1
        for o in ORIGINS:
            flow=ev.old_refine.partition(ref[o],o,'flow' if partition=='flow_volatility' else 'flow_clock')
            volatility,energy=volatility_gates(y[:o]);gate=np.concatenate([flow*(1-volatility)[None,:,None],flow*volatility[None,:,None]],-1)
            assert np.allclose(gate.sum(-1),1)
            corr=np.stack([teachers[t][o]-ref[o] for t in TEACHERS],-1)
            xs[o]=(corr[...,None]*gate[...,None,:]).reshape(H,30,-1)
        for ptype in ['anchor','neural']:
            center=np.zeros(4*ng)
            if ptype=='neural':center[2*ng:]=.5
            for loss in ['mean','minimax']:
                name=partition+'_'+ptype+'_'+loss;predictions[name]={}
                for o in ORIGINS:
                    prior=[s for s in ORIGINS if s+H<=o];theta=center.copy();info=dict(cold=True)
                    if prior:
                        w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xs[s] for s in prior]);theta,info=fit(yy,b,x,w,center,linear,loss)
                    predictions[name][o]=np.maximum(ref[o]+xs[o]@theta,1)
                    ev.run.joint.write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior_origins=prior,max_label=max(prior)+H-1 if prior else None,theta=theta.tolist(),**info));audit.append(dict(origin=o,model=name,prior_origins=prior,**info))
    rows=[dict(model=name,**ev.old.report(y,p,ref)) for name,p in predictions.items()]
    for row in rows:row['practical_target_passed']=bool(row['gate_passed'] and min(row['gains_pct'].values())>=.1)
    for name,p in predictions.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
    result=dict(status='complete',variants=rows,audit=audit,practical_target_passed=[r['model'] for r in rows if r['practical_target_passed']],ordinary_gate_passed=[r['model'] for r in rows if r['gate_passed']],
      history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    ev.run.joint.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(practical_target_passed=result['practical_target_passed'],ordinary_gate_passed=result['ordinary_gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False))
if __name__=='__main__':main()
