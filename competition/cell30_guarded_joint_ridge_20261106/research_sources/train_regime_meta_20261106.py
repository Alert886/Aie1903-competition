"""Learn conditional complementary-expert weights with time-only validation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H,weights_for
from round33_protocol import metrics,METRICS
TEMP=BASE/'work/cell30_temporal_fusion_20261106_v1';BRIDGE=BASE/'work/cell30_horizon_bridge_20261106_v2'
OUT=BASE/'work/cell30_regime_meta_20261106_v1'
SPECS={f'{partition}_{schedule}_{loss}':dict(partition=partition,schedule=schedule,loss=loss)
       for partition in ['flow','flow_clock'] for schedule in ['primary','all_warm'] for loss in ['mean','minimax']}

def design(anchor,corrections,origin,partition):
    p=np.maximum(anchor,1);low=1-expit(np.log(p/3e5)/.3);tail=expit(np.log(p/1e6)/.3)
    g=np.stack([low,1-low-tail,tail],-1);assert g.min()>-1e-12
    if partition=='flow_clock':
        phase=(origin+np.arange(H)-2)*2*np.pi/288;night=(1+np.cos(phase))[:,None,None]/2
        g=np.concatenate([g*night,g*(1-night)],-1)
    x=(corrections[...,None]*g[...,None,:]).reshape(H,30,-1)
    return x

def problem(y,b,x,w):
    y,b=y.ravel()/1e6,b.ravel()/1e6;x=x.reshape(-1,x.shape[-1])/1e6;w=w.ravel();w=w/w.sum()
    masks=[y>0,y>=.3,y>=1]
    norms=np.array([np.sum(w*abs(b-y)),np.sqrt(np.sum(w*(b-y)**2)),*[np.sum(w[m]*abs(b[m]-y[m])/y[m])/w[m].sum() for m in masks]])
    def risks(theta):
        e=b+x@theta-y;ae=np.sqrt(e*e+1e-12);rmse=np.sqrt(np.sum(w*e*e)+1e-12)
        values=[np.sum(w*ae),rmse];deriv=[w*e/ae,w*e/rmse]
        for m in masks:
            weight=np.zeros_like(w);weight[m]=w[m]/(w[m].sum()*y[m]);values.append(np.sum(weight*ae));deriv.append(weight*e/ae)
        return np.array(values)/norms,np.stack([de@x/n for de,n in zip(deriv,norms)])
    reg=1e-4
    def mean(theta):
        r,j=risks(theta);return float(r.mean()+reg*np.dot(theta,theta)),j.mean(0)+2*reg*theta
    def mm(v):return float(v[-1]+reg*np.dot(v[:-1],v[:-1])),np.r_[2*reg*v[:-1],1.]
    return risks,mean,mm

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),specs=SPECS,primary=PRIMARY,
      experts=['learned full_mae04','temporal full_shared_minimax','Ridge short tau6'],
      design='Nonnegative expert correction weights by smooth predicted-flow partition, optionally clock partition; gates never use current truth',
      optimization='Mean or minimax five weighted training risk ratios; hard pooled training risk <=1.0000001; coefficients0..1; ridge1e-4; maxiter250',
      training='Completed primary or all warm forecast blocks only; inverse timestamp multiplicity and 2day recency weights; cold anchor',
      history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS};xs={}
    for o in ORIGINS:
        corrections=np.stack([np.load(PREV/f'predictions/{o}/full_mae04.npy')-anchors[o],np.load(TEMP/f'predictions/{o}/full_shared_minimax.npy')-anchors[o],np.load(BRIDGE/f'predictions/{o}/ridge_tau6.npy')-anchors[o]],-1)
        for partition in ['flow','flow_clock']:xs[o,partition]=design(anchors[o],corrections,o,partition)
    predictions={name:{} for name in SPECS};audit=[]
    for o in ORIGINS:
        for name,v in SPECS.items():
            prior=[s for s in (PRIMARY if v['schedule']=='primary' else ORIGINS[1:]) if s+H<=o]
            theta=np.zeros(xs[o,v['partition']].shape[-1]);info=dict(cold=True)
            if prior:
                w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([anchors[s] for s in prior]);x=np.concatenate([xs[s,v['partition']] for s in prior])
                risk,mean,mm=problem(yy,b,x,w)
                if v['loss']=='mean':
                    fit=minimize(mean,theta,jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),
                        constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                else:
                    fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],
                        constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                fallback=max(risk(candidate)[0])>1.000001
                if not fallback:theta=candidate
                info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),ratios=risk(theta)[0].tolist(),message=str(fit.message))
            p=np.maximum(anchors[o]+xs[o,v['partition']]@theta,1);predictions[name][o]=p
            write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior=prior,theta=theta.tolist(),last_training_label=max(prior)+288 if prior else None,**info))
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
            audit.append(dict(origin=o,variant=name,prior=prior,**info))
    rows=[dict(model=name,**score(y,p,anchors)) for name,p in predictions.items()]
    for name,p in predictions.items():
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_REGIME_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,audit=audit,specs=SPECS,gate_passed=[r['model'] for r in rows if r['comprehensive_gate_passed']],history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False))
if __name__=='__main__':main()
