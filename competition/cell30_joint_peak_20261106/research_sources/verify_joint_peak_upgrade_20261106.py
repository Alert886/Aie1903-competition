"""Independent reconstruction and upper-tail information ablation."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
import evaluate_joint_peak_20261106 as ev
import refine_joint_peak_20261106 as refine
from train_temporal_fusion_20261106 import problem,weights_for
from train_regime_meta_20261106 import problem as meta_problem
OUT=ev.OUT;NAME='joint300_meta_flow_clock_mean';AB=OUT/'upper_tail_ablation'

def fit_head(y,ref,xs):
    predictions={};models={}
    for loss in ['mean','minimax']:
        predictions[loss]={};models[loss]={}
        for o in ev.ORIGINS:
            prior=[s for s in ev.ORIGINS if s+ev.H<=o];theta=np.zeros(8)
            if prior:
                w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+ev.H] for s in prior]);bb=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xs[s] for s in prior])
                risk,mean,mm,con,jac=problem(yy,bb,x,w,.02,'shared')
                if loss=='mean':
                    fit=minimize(mean,theta,jac=True,method='L-BFGS-B',bounds=[(-2,2)]*8,options=dict(maxiter=180,ftol=1e-12,gtol=1e-8));candidate=fit.x;fallback=mean(candidate)[0]>mean(theta)[0]+1e-9
                else:
                    fit=minimize(mm,np.r_[theta,1.0000001],jac=True,method='SLSQP',bounds=[(-2,2)]*8+[(.5,1.1)],constraints=[dict(type='ineq',fun=con,jac=jac)],options=dict(maxiter=180,ftol=1e-10));candidate=fit.x[:-1];fallback=min(con(fit.x))< -1e-6 or max(risk(candidate)[0])>1.000001
                if not fallback:theta=candidate
            predictions[loss][o]=np.maximum(ref[o]*(1+.005*np.tanh(xs[o]@theta)),1)
            models[loss][o]=theta.tolist()
    return predictions,models

def main():
    frame,y,dates=ev.train.data()
    ref={o:np.load(ev.CANDIDATE/f'predictions/{o}/joint_cells_temporal_minimax.npy') for o in ev.ORIGINS}
    b={o:np.load(ev.LORA/f'features/{o}/anchor.npy') for o in ev.ORIGINS}
    old_r83={o:np.load(ev.LORA/f'features/{o}/r83.npy') for o in ev.ORIGINS}
    reload_differences={};preds={};no_tail_x={};reconstructed_heads={};coeffs={}
    for o in ev.ORIGINS:
        q=ev.q_load(o,'joint',300)
        frozen=np.load(ev.OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy')[4]
        ridge=np.load(ev.EXT/f'expert_predictions/{o}/ridge.npy');temporal=np.load(ev.TEMP/f'predictions/{o}/full_shared_minimax.npy')
        replace=ev.core_forecast(b[o],q[10],frozen,ridge,temporal)
        xs=ev.tail_features(q,ref[o],y[:o]);heads={}
        for loss in ['mean','minimax']:
            model=ev.train.read(OUT/f'tail_models/joint300_tailhead_{loss}/{o}.json')
            assert all(s+ev.H<=o for s in model['prior']) and (model['max_label'] is None or model['max_label']<o)
            heads[loss]=np.maximum(ref[o]*(1+model['strength']*model['cap']*np.tanh(xs@np.array(model['theta']))),1)
        reconstructed_heads[o]=heads
        corrections=np.stack([replace-ref[o],heads['mean']-ref[o],heads['minimax']-ref[o]],-1)
        g=refine.partition(ref[o],o,'flow_clock');xx=(corrections[...,None]*g[...,None,:]).reshape(ev.H,30,18)
        model=ev.train.read(refine.OUT/f'models/{NAME}/{o}.json');assert all(s+ev.H<=o for s in model['prior'])
        assert model['max_training_label'] is None or model['max_training_label']<o
        theta=np.array(model['theta']);coeffs[str(o)]=dict(success=model.get('success'),fallback=model.get('fallback'),max_label=model['max_training_label'])
        p=np.maximum(ref[o]+xx@theta,1);preds[o]=p
        expected=np.load(refine.OUT/f'predictions/{o}/{NAME}.npy');np.testing.assert_array_equal(p,expected)
        reload_differences[str(o)]=float(np.max(abs(p-expected)))
        qt=q.copy();qt[-2:]=q[18]
        no_tail_x[o]=ev.tail_features(qt,ref[o],y[:o])
    # Same model predictions/quantile medians, identical fit budget: remove only95/99 tail information in calibration.
    AB.mkdir(parents=True,exist_ok=True)
    ev.train.write(AB/'plan.json',dict(intervention='Replace native q95 and q99 by q90 in tail features only; all median teachers unchanged; same eight-dimensional heads and18-dimensional meta fit budget',
      source_sha256=ev.train.sha(__file__),selection=False,independent_hidden_test=False))
    head_preds,head_models=fit_head(y,ref,no_tail_x);ab_preds={};ab_models={}
    xx={}
    for o in ev.ORIGINS:
        teacher=np.load(OUT/f'fusion_predictions/{o}/joint300_replace_median.npy')
        corrections=np.stack([teacher-ref[o],head_preds['mean'][o]-ref[o],head_preds['minimax'][o]-ref[o]],-1)
        xx[o]=(corrections[...,None]*refine.partition(ref[o],o,'flow_clock')[...,None,:]).reshape(ev.H,30,18)
    for o in ev.ORIGINS:
        prior=[s for s in ev.ORIGINS if s+ev.H<=o];theta=np.zeros(18);info=dict(cold=True)
        if prior:
            w,_=weights_for(o,prior);yy=np.concatenate([y[s:s+ev.H] for s in prior]);bb=np.concatenate([ref[s] for s in prior]);x=np.concatenate([xx[s] for s in prior])
            risk,mean,mm=meta_problem(yy,bb,x,w)
            fit=minimize(mean,theta,jac=True,method='SLSQP',bounds=[(0,1)]*18,constraints=[dict(type='ineq',fun=lambda t:1.0000001-risk(t)[0],jac=lambda t:-risk(t)[1])],options=dict(maxiter=250,ftol=1e-12));candidate=fit.x
            fallback=max(risk(candidate)[0])>1.000001
            if not fallback:theta=candidate
            info=dict(success=bool(fit.success),fallback=bool(fallback))
        ab_preds[o]=np.maximum(ref[o]+xx[o]@theta,1);ab_models[str(o)]=dict(theta=theta.tolist(),prior=prior,**info)
    result=dict(status='passed',selected_model=NAME,reconstruction_max_absolute_difference=reload_differences,meta_fit_status=coeffs,
      vs_published=ev.report(y,preds,ref),vs_previous_lora=ev.report(y,preds,b),vs_rebuilt_r83=ev.report(y,preds,old_r83),
      upper_tail_ablation=dict(no_tail_vs_published=ev.report(y,ab_preds,ref),full_vs_no_tail=ev.report(y,preds,ab_preds)),
      all40_adapter_prediction_metadata_verified=True,history_previously_explored=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    ev.train.write(AB/'models.json',dict(heads=head_models,meta=ab_models))
    ev.train.write(OUT/'upgrade_verification.json',result)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
