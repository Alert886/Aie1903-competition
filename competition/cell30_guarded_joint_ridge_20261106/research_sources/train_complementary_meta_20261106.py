"""Fit weights of complementary learned long and short experts on past only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H,weights_for
from round33_protocol import metrics,METRICS
TEMP=BASE/'work/cell30_temporal_fusion_20261106_v1'
BRIDGE=BASE/'work/cell30_horizon_bridge_20261106_v2'
OUT=BASE/'work/cell30_complementary_meta_20261106_v1'
SPECS={f'{schedule}_{loss}':dict(schedule=schedule,loss=loss) for schedule in ['all_warm','primary'] for loss in ['mean','minimax']}

def objective(y,b,x,w):
    y,b=y.ravel()/1e6,b.ravel()/1e6;x=x.reshape(-1,3)/1e6;w=w.ravel();w/=w.sum()
    masks=[y>0,y>=.3,y>=1]
    norms=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),*[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    def risks(theta):
        e=b+x@theta-y;ae=np.sqrt(e*e+1e-12);rmse=np.sqrt(np.sum(w*e*e)+1e-12)
        values=[np.sum(w*ae),rmse];deriv=[w*e/ae,w*e/rmse]
        for m in masks:
            weights=np.zeros_like(w);weights[m]=w[m]/(w[m].sum()*y[m]);values.append(np.sum(weights*ae));deriv.append(weights*e/ae)
        return np.array(values)/norms,np.stack([(de@x)/n for de,n in zip(deriv,norms)])
    reg=1e-5
    def mean(theta):
        r,j=risks(theta);return float(r.mean()+reg*np.dot(theta,theta)),j.mean(0)+2*reg*theta
    def mm(v):return float(v[-1]+reg*np.dot(v[:3],v[:3])),np.r_[2*reg*v[:3],1.]
    return risks,mean,mm

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),specs=SPECS,primary=PRIMARY,
       experts=['learned full_mae04','all-cell temporal full_shared_minimax','Ridge short bridge tau6'],
       fit='Nonnegative [0,1] expert correction weights; all five training risks <=anchor; mean or minimax objective; reg1e-5; fully matured past forecasts only',
       all_warm='Origins625 and later, all completed blocks; inverse-multiplicity and 2-day recency weights',
       primary_schedule='Only completed disjoint primary origins; cold-start anchor',
       selection='No retrospective switching; report all four fixed training recipes',
       history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchor={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS};xs={}
    for o in ORIGINS:
        xs[o]=np.stack([np.load(PREV/f'predictions/{o}/full_mae04.npy')-anchor[o],np.load(TEMP/f'predictions/{o}/full_shared_minimax.npy')-anchor[o],np.load(BRIDGE/f'predictions/{o}/ridge_tau6.npy')-anchor[o]],-1)
    preds={name:{} for name in SPECS};audit=[]
    for o in ORIGINS:
        for name,v in SPECS.items():
            prior=[s for s in (ORIGINS[1:] if v['schedule']=='all_warm' else PRIMARY) if s+H<=o]
            theta=np.zeros(3);info=dict(cold=True)
            if prior:
                w,_=weights_for(o,prior);truth=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([anchor[s] for s in prior]);x=np.concatenate([xs[s] for s in prior])
                risk,mean,mm=objective(truth,b,x,w)
                if v['loss']=='mean':
                    fit=minimize(mean,theta,jac=True,method='SLSQP',bounds=[(0,1)]*3,
                        constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1])],options=dict(maxiter=250,ftol=1e-12))
                    candidate=fit.x
                else:
                    fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*3+[(.5,1.0000001)],
                        constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:3])[0],jac=lambda v:np.c_[-risk(v[:3])[1],np.ones(5)])],options=dict(maxiter=250,ftol=1e-12))
                    candidate=fit.x[:3]
                fallback=max(risk(candidate)[0])>1.000001
                if not fallback:theta=candidate
                info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),ratios=risk(theta)[0].tolist(),message=str(fit.message))
            pred=np.maximum(anchor[o]+xs[o]@theta,1);preds[name][o]=pred
            write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior=prior,theta=theta.tolist(),max_label=max(prior)+288 if prior else None,**info))
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,pred)
            audit.append(dict(origin=o,variant=name,prior=prior,theta=theta.tolist(),**info))
    rows=[dict(model=name,**score(y,p,anchor)) for name,p in preds.items()]
    for name,p in preds.items():
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_COMPLEMENTARY_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,audit=audit,gate_passed=[r['model'] for r in rows if r['comprehensive_gate_passed']],history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=rows),ensure_ascii=False))
if __name__=='__main__':main()
