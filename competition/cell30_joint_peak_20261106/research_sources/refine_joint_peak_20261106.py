"""Flow/probability routing and past-only meta calibration of joint updates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_joint_peak_20261106 as ev
from train_regime_meta_20261106 import problem
from train_temporal_fusion_20261106 import weights_for
OUT=ev.OUT/'refinement_v1';ORIGINS=ev.ORIGINS;PRIMARY=ev.PRIMARY;H=ev.H
GATES=['flow_high','probability_high','protect_mid','quarter_tailhead']
META={f'{partition}_{loss}':dict(partition=partition,loss=loss) for partition in ['flow','flow_clock'] for loss in ['mean','minimax']}

def partition(b,o,kind):
    low=1-expit(np.log(np.maximum(b,1)/3e5)/.3);tail=expit(np.log(np.maximum(b,1)/1e6)/.3)
    g=np.stack([low,1-low-tail,tail],-1)
    if kind=='flow_clock':
        phase=(o+np.arange(H)-2)*2*np.pi/288;night=(1+np.cos(phase))[:,None,None]/2
        g=np.concatenate([g*night,g*(1-night)],-1)
    return g

def main():
    assert not (OUT/'plan.json').exists()
    ev.train.write(OUT/'plan.json',dict(source_sha256=ev.train.sha(__file__),teachers=['joint100','joint300','joint_peak100','joint_peak300'],gates=GATES,meta=META,
       flow_high='clip((reference-300k)/700k,0,1)',probability_high='Native quantile-mass P(y>=1M)',
       protect_mid='Low and high predicted-flow partitions retain update; medium partition retains reference',
       quarter_tailhead='0.75 median-replacement teacher +0.25 separately trained tailhead_mean',
       meta_fit='Nonnegative weights0..1 of median replacement, mean tail head, minimax tail head by predicted-flow/clock partitions; five weighted past-risk constraints; all completed past blocks only; cold reference',
       objective='Mean or minimax of five normalized risks plus1e-4 ridge; same fixed3 primary development windows',
       post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False))
    frame,y,dates=ev.train.data();template=pd.read_csv(ev.OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(ev.CANDIDATE/f'predictions/{o}/joint_cells_temporal_minimax.npy') for o in ORIGINS}
    preds={};audit=[];profiles=[]
    for method in ev.train.METHODS:
        for step in ev.train.STEPS:
            key=f'{method}{step}'
            teachers={suffix:{o:np.load(ev.OUT/f'fusion_predictions/{o}/{key}_{suffix}.npy') for o in ORIGINS} for suffix in ['replace_median','tailhead_mean','tailhead_minimax']}
            xx={}
            for gate in GATES:preds[key+'_'+gate]={}
            for o in ORIGINS:
                b=ref[o];t=teachers['replace_median'][o];q=ev.q_load(o,method,step)
                flow=np.clip((b-3e5)/7e5,0,1);p1=np.sum(ev.mass(ev.train.LEVELS)[:,None,None]*(q>=1e6),axis=0)
                low=1-expit(np.log(b/3e5)/.3);tail=expit(np.log(b/1e6)/.3)
                for gate,w in [('flow_high',flow),('probability_high',p1),('protect_mid',low+tail)]:preds[key+'_'+gate][o]=np.maximum(b+w*(t-b),1)
                preds[key+'_quarter_tailhead'][o]=.75*t+.25*teachers['tailhead_mean'][o]
                corrections=np.stack([teachers[suffix][o]-b for suffix in ['replace_median','tailhead_mean','tailhead_minimax']],-1)
                for kind in ['flow','flow_clock']:
                    g=partition(b,o,kind);xx[o,kind]=(corrections[...,None]*g[...,None,:]).reshape(H,30,-1)
            for label,spec in META.items():
                name=key+'_meta_'+label;preds[name]={}
                for o in ORIGINS:
                    prior=[s for s in ORIGINS if s+H<=o];theta=np.zeros(xx[o,spec['partition']].shape[-1]);info=dict(cold=True)
                    if prior:
                        w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);b=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xx[s,spec['partition']] for s in prior])
                        risk,mean,mm=problem(yy,b,x,w)
                        if spec['loss']=='mean':
                            fit=minimize(mean,theta,jac=True,method='SLSQP',bounds=[(0,1)]*len(theta),constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
                        else:
                            fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(0,1)]*len(theta)+[(.5,1.0000001)],constraints=[dict(type='ineq',fun=lambda v:v[-1]-risk(v[:-1])[0],jac=lambda v:np.c_[-risk(v[:-1])[1],np.ones(5)])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x[:-1]
                        fallback=max(risk(candidate)[0])>1.000001
                        if not fallback:theta=candidate
                        info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risk(theta)[0].tolist())
                    p=np.maximum(ref[o]+xx[o,spec['partition']]@theta,1);preds[name][o]=p
                    ev.train.write(OUT/f'models/{name}/{o}.json',dict(origin=o,prior=prior,max_training_label=max(prior)+288 if prior else None,theta=theta.tolist(),**info))
                    audit.append(dict(origin=o,model=name,prior=prior,**info))
            yy=np.concatenate([y[o:o+H] for o in PRIMARY]);b=np.concatenate([ref[o] for o in PRIMARY]);p=np.concatenate([teachers['replace_median'][o] for o in PRIMARY])
            for lo,hi in [(0,3e5),(3e5,1e6),(1e6,2e6),(2e6,float('inf'))]:
                mask=(b>=lo)&(b<hi);delta=abs(b-yy)-abs(p-yy)
                m300=mask&(yy>=3e5)
                profiles.append(dict(model=key,forecast_band=[lo,None if np.isinf(hi) else hi],point_count=int(mask.sum()),
                  mae_gain_contribution_pct=float(100*delta[mask].sum()/abs(b-yy).sum()),
                  squared_error_gain_contribution_pct=float(100*(((b-yy)**2-(p-yy)**2)[mask]).sum()/((b-yy)**2).sum()),
                  masked300_gain_contribution_pct=float(100*(delta[m300]/yy[m300]).sum()/(abs(b-yy)[yy>=3e5]/yy[yy>=3e5]).sum())))
    rows=[dict(model=name,**ev.report(y,p,ref)) for name,p in preds.items()]
    for name,p in preds.items():
        for o in ORIGINS:
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_REFINED_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,profiles=profiles,audit=audit,gate_passed=[r['model'] for r in rows if r['gate_passed']],
       post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    ev.train.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False))
if __name__=='__main__':main()
