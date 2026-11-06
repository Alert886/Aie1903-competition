"""Compare true joint adaptation/full tails to the published guarded control."""
import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
from pathlib import Path
import sys,json,time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import joint_peak_training_20261106 as train
from train_temporal_fusion_20261106 import problem,weights_for
from round33_protocol import metrics,METRICS
OUT=train.OUT;OLD=train.OLD;H=289;ORIGINS=train.ALL;PRIMARY=train.PRIMARY
LORA=BASE/'work/cell30_learned_fusion_v1'
CANDIDATE=BASE/'work/cell30_guarded_calibrated_20261106_v2'
EXT=BASE/'work/cell30_external_fusion_replay_v1/experiment_v1'
TEMP=BASE/'work/cell30_temporal_fusion_20261106_v1'
OLDJOINT=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
SPECS={f'{method}{step}_{fusion}':dict(method=method,step=step,fusion=fusion)
       for method in train.METHODS for step in train.STEPS for fusion in ['replace_median','delta_median','blend05','tail_guard']}

def register():
    if (OUT/'evaluation_plan.json').exists():return
    train.write(OUT/'evaluation_plan.json',dict(specs=SPECS,primary=PRIMARY,reference='Published joint_cells_temporal_minimax candidate',
       replace='Exact published guarded formula, replace only cross-cell adapted median',
       delta='Published candidate+0.125*clip(newmedian-publishedoldjointmedian,+/-0.1*candidate), same negative-peak guard',
       blend05='95% published candidate+5% new median',
       tail_guard='Median replacement plus positive full21-minus-trim9 integral difference, times0.025*flowgate, capped0.5% of reference',
       controls=['Old independent300-step adapters predicted as native32 group','Frozen base predicted as native32 group'],
       tail_head='8 features from upper-tail span/skew, P>=1M, flow, and observed per-cell burst frequency; fit equal-five mean or minimax on completed past blocks only, cap2% times strength0.25',
       selection='Past primary windows only, five pooled past metrics all improve; otherwise retain published reference',
       promotion='Five pooled metrics lower vs published candidate; MAE/RMSE jointly lower in >=2/3 primary windows',
       source_sha256=train.sha(__file__),history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))

def mass(levels):
    levels=np.array(levels);bounds=np.r_[0,(levels[:-1]+levels[1:])/2,1]
    w=np.diff(bounds);assert abs(w.sum()-1)<1e-12
    return w

def report(y,pred,ref):
    yy=np.concatenate([y[o:o+H] for o in PRIMARY]);pp=np.concatenate([pred[o] for o in PRIMARY]);bb=np.concatenate([ref[o] for o in PRIMARY])
    s,b=metrics(yy,pp),metrics(yy,bb)
    windows=[dict(origin=o,gains_pct=dict(zip(METRICS,(100*(1-metrics(y[o:o+H],pred[o])/metrics(y[o:o+H],ref[o]))).tolist()))) for o in PRIMARY]
    wins=sum(w['gains_pct']['MAE']>0 and w['gains_pct']['RMSE']>0 for w in windows)
    return dict(metrics=dict(zip(METRICS,s.tolist())),gains_pct=dict(zip(METRICS,(100*(1-s/b)).tolist())),
       windows=windows,dual_absolute_winning_windows=wins,all_five_improved=bool((s<b).all()),gate_passed=bool((s<b).all() and wins>=2))

def core_forecast(b,q,f,r,temporal):
    flow=np.clip((b-6e5)/6e5,0,1)
    delta=.125*np.clip(q-f,-.1*b,.1*b);delta*=np.where(delta<0,1-flow,1)
    rd=.5*np.clip(.05*flow*(r-b),-.02*b,.02*b)
    return .9*np.maximum(b+delta+rd,1)+.1*temporal

def q_load(o,method,step):
    if o==336:return np.load(OUT/f'controls/{o}/frozen_native32/quantiles.npy')
    parts=[]
    for seed in train.SEEDS:
        folder=OUT/f'quantiles/{o}/{method}/step{step}/s{seed}';meta=train.read(folder/'complete.json')
        assert meta['max_training_label']<o and meta['future_mutation_equal']
        assert train.sha(folder/'quantiles.npy')==meta['prediction_sha256']
        assert train.sha(OUT/meta['adapter']/'adapter_model.safetensors')==meta['adapter_sha256']
        parts.append(np.load(folder/'quantiles.npy'))
    q=np.mean(parts,axis=0);assert q.shape==(21,H,30) and np.isfinite(q).all()
    return q

def tail_features(q,b,prefix):
    w=mass(train.LEVELS);mean=np.sum(w[:,None,None]*q,axis=0)
    trim=q[[2,4,6,8,10,12,14,16,18]];trimmean=np.sum(mass(np.arange(1,10)/10)[:,None,None]*trim,axis=0)
    flow=np.clip((b-6e5)/6e5,0,1)
    probability=np.sum(w[:,None,None]*(q>=1e6),axis=0)
    fields=np.stack([flow*np.clip((q[-1]-q[-2])/b,0,5),flow*np.clip((mean-trimmean)/b,-2,5),flow*probability,flow],-1)
    past=prefix[-288:];freq=(past>2*np.maximum(np.median(past,axis=0),1)).mean(0)
    return np.concatenate([fields,fields*freq[None,:,None]],axis=-1)

def main():
    register();assert train.read(OUT/'execution_state.json')['status']=='predictions_complete'
    assert not (OUT/'evaluation.json').exists()
    frame,y,dates=train.data();template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    ref={o:np.load(CANDIDATE/f'predictions/{o}/joint_cells_temporal_minimax.npy') for o in ORIGINS}
    b={o:np.load(LORA/f'features/{o}/anchor.npy') for o in ORIGINS}
    temporal={o:np.load(TEMP/f'predictions/{o}/full_shared_minimax.npy') for o in ORIGINS}
    frozen={o:np.load(OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy')[4] for o in ORIGINS}
    ridge={o:np.load(EXT/f'expert_predictions/{o}/ridge.npy') for o in ORIGINS}
    oldmedian={o:np.load(OLDJOINT/f'quantiles/{o}/joint_cells/frozen/quantiles.npy')[4] if o==336 else np.mean([np.load(OLDJOINT/f'quantiles/{o}/joint_cells/adapted_s{s}/quantiles.npy')[4] for s in train.SEEDS],axis=0) for o in ORIGINS}
    qs={};xs={};preds={name:{} for name in SPECS};standalone=[];head_audit=[]
    for method in train.METHODS:
        for step in train.STEPS:
            key=f'{method}{step}';single={}
            for o in ORIGINS:
                q=q_load(o,method,step);qs[key,o]=q;median=q[10];single[o]=median
                xs[key,o]=tail_features(q,ref[o],y[:o]);assert xs[key,o].shape==(H,30,8)
                changed=y.copy();changed[o:]=1e12
                np.testing.assert_array_equal(xs[key,o],tail_features(q,ref[o],changed[:o]))
                for fusion in ['replace_median','delta_median','blend05','tail_guard']:
                    name=key+'_'+fusion
                    if fusion in ['replace_median','tail_guard']:
                        p=core_forecast(b[o],median,frozen[o],ridge[o],temporal[o])
                        if fusion=='tail_guard':
                            fullmean=np.sum(mass(train.LEVELS)[:,None,None]*q,axis=0)
                            trim=q[[2,4,6,8,10,12,14,16,18]];trimmean=np.sum(mass(np.arange(1,10)/10)[:,None,None]*trim,axis=0)
                            delta=.025*np.clip((ref[o]-6e5)/6e5,0,1)*np.maximum(fullmean-trimmean,0)
                            p+=np.minimum(delta,.005*ref[o])
                    elif fusion=='delta_median':
                        delta=.125*np.clip(median-oldmedian[o],-.1*ref[o],.1*ref[o]);flow=np.clip((ref[o]-6e5)/6e5,0,1)
                        delta*=np.where(delta<0,1-flow,1);p=ref[o]+delta
                    else:p=.95*ref[o]+.05*median
                    preds[name][o]=np.maximum(p,1)
            old_native={o:np.load(OUT/f'controls/{o}/frozen_native32/quantiles.npy')[10] if o==336 else np.mean([np.load(OUT/f'controls/{o}/old_adapter_native32/s{s}/quantiles.npy')[10] for s in train.SEEDS],axis=0) for o in ORIGINS}
            standalone.append(dict(model=key,vs_old_adapter_native32=report(y,single,old_native)))
    for label in ['old_adapter_native32','frozen_native32']:
        preds[label]={}
        for o in ORIGINS:
            if label=='frozen_native32' or o==336:q=np.load(OUT/f'controls/{o}/frozen_native32/quantiles.npy')
            else:q=np.mean([np.load(OUT/f'controls/{o}/old_adapter_native32/s{s}/quantiles.npy') for s in train.SEEDS],axis=0)
            preds[label][o]=core_forecast(b[o],q[10],frozen[o],ridge[o],temporal[o])
    for method in train.METHODS:
        for step in train.STEPS:
            key=f'{method}{step}'
            for loss in ['mean','minimax']:
                name=key+'_tailhead_'+loss;preds[name]={}
                for o in ORIGINS:
                    prior=[s for s in ORIGINS if s+H<=o];theta=np.zeros(8);info=dict(cold=True)
                    if prior:
                        weights,_=weights_for(o,prior);yy=np.concatenate([y[s:s+H] for s in prior]);bb=np.concatenate([ref[s] for s in prior]);xx=np.concatenate([xs[key,s] for s in prior])
                        risk,mean,mm,con,jac=problem(yy,bb,xx,weights,.02,'shared')
                        if loss=='mean':
                            fit=minimize(mean,theta,jac=True,method='L-BFGS-B',bounds=[(-2,2)]*8,options=dict(maxiter=180,ftol=1e-12,gtol=1e-8));candidate=fit.x
                            fallback=mean(candidate)[0]>mean(theta)[0]+1e-9
                        else:
                            fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(-2,2)]*8+[(.5,1.1)],constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=180,ftol=1e-10));candidate=fit.x[:-1]
                            fallback=min(con(fit.x))< -1e-6 or max(risk(candidate)[0])>1.000001
                        if not fallback:theta=candidate
                        info=dict(cold=False,success=bool(fit.success),fallback=bool(fallback),training_risk_ratios=risk(theta)[0].tolist())
                    p=np.maximum(ref[o]*(1+.25*.02*np.tanh(xs[key,o]@theta)),1);preds[name][o]=p
                    folder=OUT/f'tail_models/{name}';train.write(folder/f'{o}.json',dict(origin=o,prior=prior,max_label=max(prior)+288 if prior else None,theta=theta.tolist(),cap=.02,strength=.25,**info))
                    restored=train.read(folder/f'{o}.json');check=np.maximum(ref[o]*(1+restored['strength']*restored['cap']*np.tanh(xs[key,o]@np.array(restored['theta']))),1)
                    np.testing.assert_array_equal(p,check);head_audit.append(dict(origin=o,model=name,prior=prior,reload_max_difference=0,**info))
    selected={};selection=[]
    for o in ORIGINS:
        past=[s for s in PRIMARY if s+H<=o];eligible=[]
        if past:
            yy=np.concatenate([y[s:s+H] for s in past]);bs=metrics(yy,np.concatenate([ref[s] for s in past]))
            for name,p in preds.items():
                ratios=metrics(yy,np.concatenate([p[s] for s in past]))/bs
                if (ratios<1).all():eligible.append((float(ratios.mean()),name))
        chosen=min(eligible)[1] if eligible else 'published_control';selected[o]=preds[chosen][o] if chosen!='published_control' else ref[o]
        selection.append(dict(origin=o,chosen=chosen,completed_primary=past))
    preds['causal_selected']=selected
    rows=[dict(model=name,**report(y,p,ref)) for name,p in preds.items()]
    for name,p in preds.items():
        for o in ORIGINS:
            path=OUT/f'fusion_predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p[o])
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_JOINT_PEAK_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
        checked=pd.read_csv(path);assert checked.shape==(289,31) and list(checked)==list(template) and checked.iloc[:,0].equals(template.iloc[:,0])
        assert np.isfinite(checked.iloc[:,1:]).all().all() and (checked.iloc[:,1:]>=1).all().all()
    result=dict(status='complete',variants=rows,standalone=standalone,head_audit=head_audit,selection=selection,
      gate_passed=[r['model'] for r in rows if r['gate_passed']],history_previously_explored=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    train.write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows]),ensure_ascii=False),flush=True)

if __name__=='__main__':
    if '--register' in sys.argv:register()
    else:main()
