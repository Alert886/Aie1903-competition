"""All-cell, temporally purged, uniqueness-weighted fusion calibration."""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys
import hashlib
import json
import time
import traceback
import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE=Path('/ai/aie1903')
OLD=BASE/'work/r83_reconstruction_v1/competition'
PREV=BASE/'work/cell30_learned_fusion_v1'
OUT=BASE/'work/cell30_temporal_fusion_20261106_v1'
sys.path.insert(0,str(OLD/'portal_routes_20261031'))
from round33_protocol import metrics,METRICS
ORIGINS=[336,625,861,1150,1439,1728]
PRIMARY=[861,1150,1439]
H=289
VARIANTS={f'{family}_{scope}_{loss}':dict(family=family,scope=scope,loss=loss,cap=.02)
 for family in ['full','ablation'] for scope in ['shared','cell'] for loss in ['mean','minimax']}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def features(y,origin,anchor,family,scope):
    past=y[:origin].copy()
    clock=(origin+np.arange(H)-2)*2*np.pi/288
    broadcast=lambda v:np.broadcast_to(v,anchor.shape)
    momentum=np.clip(np.log((past[-12:].mean(0)+1)/(past[-288:].mean(0)+1)),-1,1)
    phi=np.stack([np.ones_like(anchor),broadcast(np.sin(clock)[:,None]),broadcast(np.cos(clock)[:,None]),
        np.clip(np.log(np.maximum(anchor,1)/1e6)/3,-1,1),broadcast(momentum),broadcast((np.arange(H)/288)[:,None])],-1)
    cached=np.load(PREV/f'features/{origin}/{family}.npy')
    parts=[cached,phi]
    if scope=='cell':parts.append(np.broadcast_to(np.eye(30)[None,:,:],(H,30,30)))
    x=np.concatenate(parts,-1)
    assert x.shape[:2]==(H,30) and np.isfinite(x).all()
    return x

def problem(y,b,x,w,cap,scope):
    y,b=y.ravel()/1e6,b.ravel()/1e6
    x=x.reshape(-1,x.shape[-1]);w=w.ravel();w=w/w.sum()
    assert (y>0).all() and np.isfinite(x).all()
    masks=[y>0,y>=.3,y>=1]
    normals=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),
        *[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    reg=np.full(x.shape[1],.002)
    if scope=='cell':reg[-30:]=.02
    def evaluate(theta):
        z=np.tanh(x@theta);p=b*(1+cap*z);e=p-y
        # 1-unit smoothing in original traffic units, shared across all recipes.
        ae=np.sqrt(e*e+1e-12);dp=b*cap*(1-z*z)
        mae=np.sum(w*ae);rmse=np.sqrt(np.sum(w*e*e)+1e-12)
        values=[mae,rmse];derivatives=[w*e/ae,w*e/rmse]
        for m in masks:
            weights=np.zeros_like(w);weights[m]=w[m]/(w[m].sum()*y[m])
            values.append(np.sum(weights*ae));derivatives.append(weights*e/ae)
        ratios=np.array(values)/normals
        jac=np.stack([(de*dp)@x/norm for de,norm in zip(derivatives,normals)])
        return ratios,jac
    def mean(theta):
        r,j=evaluate(theta)
        return float(r.mean()+np.dot(reg,theta*theta)),j.mean(0)+2*reg*theta
    def mm_objective(v):return float(v[-1]+np.dot(reg,v[:-1]**2)),np.r_[2*reg*v[:-1],1.]
    def constraints(v):return v[-1]-evaluate(v[:-1])[0]
    def cjac(v):return np.c_[-evaluate(v[:-1])[1],np.ones(5)]
    return evaluate,mean,mm_objective,constraints,cjac

def weights_for(origin,prior):
    ix=np.concatenate([np.arange(s,s+H) for s in prior])
    assert ix.max()<origin
    ids,counts=np.unique(ix,return_counts=True)
    count=dict(zip(ids.tolist(),counts.tolist()))
    w=np.array([np.exp(-(origin-1-t)/576)/count[int(t)] for t in ix])
    return np.broadcast_to(w[:,None],(len(w),30)).copy(),ix

def score(y,pred,anchor):
    yy=np.concatenate([y[o:o+H] for o in PRIMARY]);pp=np.concatenate([pred[o] for o in PRIMARY]);bb=np.concatenate([anchor[o] for o in PRIMARY])
    s,control=metrics(yy,pp),metrics(yy,bb)
    windows=[dict(origin=o,gains_pct=dict(zip(METRICS,(100*(1-metrics(y[o:o+H],pred[o])/metrics(y[o:o+H],anchor[o]))).tolist()))) for o in PRIMARY]
    wins=sum(w['gains_pct']['MAE']>0 and w['gains_pct']['RMSE']>0 for w in windows)
    return dict(metrics=dict(zip(METRICS,s.tolist())),gains_pct=dict(zip(METRICS,(100*(1-s/control)).tolist())),
                all_five_improved=bool((s<control).all()),dual_absolute_winning_windows=wins,
                comprehensive_gate_passed=bool((s<control).all() and wins>=2),windows=windows)

def main():
    assert not (OUT/'plan.json').exists(),'Completed experiments remain immutable'
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),variants=VARIANTS,origins=ORIGINS,primary=PRIMARY,horizon=H,
       temporal_purge='Include all completed past forecast blocks, max label < origin; overlapping training rows inverse-multiplicity weighted, never claimed independent samples',
       training='All 30 recurring cells permitted; optional strongly regularized cell intercepts; no current or future validation labels',
       time_weights='Exponential recency e^(-(origin-1-label)/576), divided by timestamp multiplicity',
       loss='Equal five normalized weighted training risks or minimax five risks plus ridge regularization',
       caps=.02,ridge=.002,cell_ridge=.02,maxiter=180,
       evaluation='Same three disjoint pooled official-metric windows; comparable to previous LoRA anchor; no metric averaging across distinct files',
       selection='Only completed primary windows, all five pooled historical risks improve, then smallest mean ratio; otherwise anchor',
       history_previously_explored=True,independent_hidden_test=False,official_score_used=False,automatic_submission=False))
    frame=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    xs={};preds={name:{} for name in VARIANTS};audit=[];checks=[];start=time.monotonic()
    for o in ORIGINS:
        prior=[s for s in ORIGINS if s+H<=o]
        for family in ['full','ablation']:
            for scope in ['shared','cell']:
                x=features(y,o,anchors[o],family,scope)
                mutated=y.copy();mutated[o:]=1e12
                np.testing.assert_array_equal(x,features(mutated,o,anchors[o],family,scope))
                xs[o,family,scope]=x
                dest=OUT/f'features/{o}/{family}_{scope}.npy';dest.parent.mkdir(parents=True,exist_ok=True);np.save(dest,x)
        np.save(OUT/f'features/{o}/anchor.npy',anchors[o])
        for name,v in VARIANTS.items():
            theta=np.zeros(xs[o,v['family'],v['scope']].shape[-1]);info=dict(cold=True)
            if prior:
                w,indices=weights_for(o,prior)
                xx=np.concatenate([xs[s,v['family'],v['scope']] for s in prior])
                yy=np.concatenate([y[s:s+H] for s in prior]);bb=np.concatenate([anchors[s] for s in prior])
                evaluate,mean,mm,con,jac=problem(yy,bb,xx,w,v['cap'],v['scope'])
                if len(checks)<2:
                    rng=np.random.default_rng(1903);probe=rng.normal(0,.05,len(theta));_,g=mean(probe)
                    errors=[]
                    for k in [0,len(theta)//2,len(theta)-1]:
                        d=np.zeros_like(probe);d[k]=1e-5
                        numeric=(mean(probe+d)[0]-mean(probe-d)[0])/2e-5
                        errors.append(abs(numeric-g[k]))
                    assert max(errors)<1e-6,errors
                    checks.append(dict(variant=name,max_gradient_error=max(errors)))
                if v['loss']=='mean':
                    fit=minimize(mean,theta,jac=True,method='L-BFGS-B',bounds=[(-2,2)]*len(theta),options=dict(maxiter=180,ftol=1e-12,gtol=1e-8))
                    candidate=fit.x;fallback=mean(candidate)[0]>mean(theta)[0]+1e-9
                else:
                    fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(-2,2)]*len(theta)+[(.5,1.1)],
                        constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=180,ftol=1e-10))
                    candidate=fit.x[:-1]
                    fallback=min(con(fit.x))< -1e-6 or max(evaluate(candidate)[0])>1.000001
                if not fallback:theta=candidate
                info=dict(cold=False,success=bool(fit.success),message=str(fit.message),iterations=int(fit.nit),fallback=bool(fallback),
                          training_risk_ratios=evaluate(theta)[0].tolist(),training_unique_timestamps=len(np.unique(indices)))
            x=xs[o,v['family'],v['scope']]
            pred=np.maximum(anchors[o]*(1+v['cap']*np.tanh(x@theta)),1)
            path=OUT/f'models/{name}/{o}.json'
            write(path,dict(origin=o,prior=prior,last_training_label=max(prior)+288 if prior else None,
                            theta=theta.tolist(),cap=v['cap'],variant=v,**info))
            restored=json.loads(path.read_text());reload=np.maximum(anchors[o]*(1+restored['cap']*np.tanh(x@np.array(restored['theta']))),1)
            np.testing.assert_array_equal(pred,reload)
            preds[name][o]=pred
            dst=OUT/f'predictions/{o}/{name}.npy';dst.parent.mkdir(parents=True,exist_ok=True);np.save(dst,pred)
            audit.append(dict(origin=o,variant=name,prior=prior,reload_max_absolute_difference=0,**info))
            write(OUT/'progress.json',dict(status='running',completed=len(audit),last=dict(origin=o,variant=name),seconds=time.monotonic()-start))
            print('FIT',o,name,info,flush=True)
    selected={family:{} for family in ['full','ablation']};selection=[]
    for o in ORIGINS:
        past=[s for s in PRIMARY if s+H<=o]
        for family in selected:
            candidates=[]
            if past:
                truth=np.concatenate([y[s:s+H] for s in past]);control=metrics(truth,np.concatenate([anchors[s] for s in past]))
                for name,v in VARIANTS.items():
                    if v['family']!=family:continue
                    ratios=metrics(truth,np.concatenate([preds[name][s] for s in past]))/control
                    if (ratios<1).all():candidates.append((float(ratios.mean()),name))
            chosen=min(candidates)[1] if candidates else 'anchor'
            selected[family][o]=preds[chosen][o] if chosen!='anchor' else anchors[o]
            selection.append(dict(origin=o,family=family,chosen=chosen,completed_primary=past))
    rows=[dict(model=name,**score(y,pred,anchors)) for name,pred in preds.items()]
    selectors=[dict(model=family,**score(y,pred,anchors)) for family,pred in selected.items()]
    exports=[]
    for name,pred in {**preds,**{f'{family}_selected':p for family,p in selected.items()}}.items():
        table=template.copy();table.iloc[:,1:]=pred[1728]
        target=OUT/f'submissions/CELL30_TEMPORAL_{name}.csv';target.parent.mkdir(parents=True,exist_ok=True)
        table.to_csv(target,index=False,float_format='%.10f')
        exports.append(dict(file=target.name,sha256=sha(target)))
    result=dict(status='complete',variants=rows,selectors=selectors,selection=selection,audit=audit,
                gradient_checks=checks,exports=exports,seconds=time.monotonic()-start,
                gate_passed=[r['model'] for r in rows+selectors if r['comprehensive_gate_passed']],
                history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result);write(OUT/'progress.json',dict(status='complete',seconds=result['seconds']))
    print('FINAL',json.dumps({k:result[k] for k in ['gate_passed','seconds','variants','selectors']},ensure_ascii=False),flush=True)

if __name__=='__main__':
    try:main()
    except Exception:write(OUT/'failure.json',dict(error=traceback.format_exc()));raise
