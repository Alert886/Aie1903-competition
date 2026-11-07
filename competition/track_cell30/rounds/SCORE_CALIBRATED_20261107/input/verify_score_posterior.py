"""Rebuild calibrated probabilities from fitted duals and reproduce the second CSV."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from select_today_cell30 import sha,write,OFFICIAL,NAMES
from score_constrained_posterior import MASS,SCORES,action

def expected_metrics(p,q,y):
    e=np.abs(p.reshape(-1,1)-y);n=len(y)
    m=[np.sum(e*q)/n,np.sqrt(np.sum(e*e*q)/n)]
    for threshold in (0,300000,1000000):
        mask=(y>0) if threshold==0 else (y>=threshold)
        inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
        m.append(100*np.sum(q*mask*e*inv)/np.sum(q*mask))
    return np.array(m)

def reconstruct(values,predictions,share,params):
    n,k=values.shape;mass=np.r_[(1-share)*MASS,share*MASS,1e-8];mass/=mass.sum()
    prior=np.broadcast_to(mass,(n,k));inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    masks=[values>0,values>=300000,values>=1000000]
    frequencies=[np.mean(np.sum(prior*m,axis=1)) for m in masks]
    features=[]
    for pred,metric in zip(predictions,SCORES):
        error=abs(pred.ravel()[:,None]-values)
        features += [error/OFFICIAL[0],error**2/OFFICIAL[1]**2]
        for i,mask in enumerate(masks):features.append(mask*(100*error*inv-metric[i+2])/(OFFICIAL[i+2]*frequencies[i]))
    features=np.stack(features,axis=-1);center=np.sum(features*prior[...,None],axis=1)
    logweights=np.log(prior)+np.einsum('nkd,di,i->nk',features-center[:,None],params['whitening'],params['dual'])
    return softmax(logweights,axis=1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--trial',type=Path,required=True)
    p.add_argument('--posterior',type=Path,required=True);a=p.parse_args()
    report=json.loads((a.posterior/'SCORE_CONSTRAINED_POSTERIOR_REPORT.json').read_text())
    assert sha(Path(__file__).parent/'score_constrained_posterior.py')==report['source_sha256']
    paths=[a.study/'frozen_bundle/CELL30_FROZEN_OVERALL_RESEARCH.csv',a.trial/'CELL30_SUBSTANTIAL_RESEARCH.csv',
        a.trial/'CELL30_TODAY_GUARDED_TRIAL.csv',a.trial/'cell30_R65_SEVEN_FAMILY_GRAND_PARETO_WEEKEND_ADAPTED.csv']
    hashes=['d5fa6644b763cae0163774a8d4ed7de9bbbef7f023ba4d7b8120873db4ae32cb',
        '8009c7122ed50750053fd20415f52aad0423a4bef0e898554f3ceb5beb908d6e',
        'bdea54a84a8760d201cf51a534ac1573bc5eebd01124550474e6b68534262b53',
        'b493b1ce34a32171de64a791ffc0b99aef9c44c2a99b152f1f33144178d7b653']
    assert [sha(path) for path in paths]==hashes
    frames=[pd.read_csv(path) for path in paths];ps=[f.iloc[:,1:].to_numpy(float) for f in frames]
    feedback=json.loads((a.trial/'FIRST_OFFICIAL_FEEDBACK_20261107.json').read_text())
    np.testing.assert_array_equal(SCORES[2],[feedback['metrics'][name] for name in NAMES])
    values=np.load(a.posterior/'synthetic_support.npy',allow_pickle=False)
    assert values.shape==(8670,43) and np.isfinite(values).all() and (values>=0).all()
    qs=[];actions=[];replays=[]
    for share in (.5,.75):
        path=a.posterior/f'posterior_share{share}.npz'
        with np.load(path,allow_pickle=False) as z:
            params={k:z[k] for k in z.files};q=reconstruct(values,ps,share,params)
        np.testing.assert_allclose(q,params['probabilities'],rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(q.sum(1),1.,rtol=1e-12,atol=1e-12)
        fitted=np.array([expected_metrics(pred,q,values) for pred in ps])
        np.testing.assert_allclose(fitted,params['metric_predictions'],rtol=1e-10,atol=1e-6)
        error=float(np.max(abs(fitted/SCORES-1)*100));assert error<.1
        qs.append(q);actions.append(action(ps[0],q,values))
        replays.append(dict(share=share,parameters_sha256=sha(path),score_fit_error_max_pct=error,
            probabilities_reconstructed_from_dual_parameters=True))
    selected=report['selected'];assert selected['kind']=='consensus'
    ds=[point-ps[0] for point in actions]
    delta=np.where(ds[0]*ds[1]>=0,np.sign(ds[0])*np.minimum(abs(ds[0]),abs(ds[1])),0.)
    pred=ps[0]+selected['budget_shrink']*selected['strength']*delta
    csv=a.posterior/'CELL30_SECOND_SCORE_CALIBRATED.csv';frame=pd.read_csv(csv)
    assert frame.shape==(289,31) and frame.columns.equals(frames[0].columns) and frame.timestamp.equals(frames[0].timestamp)
    np.testing.assert_allclose(frame.iloc[:,1:],pred,rtol=1e-12,atol=1e-6)
    assert sha(csv)==report['candidate_sha256']
    observed=frame.iloc[:,1:].to_numpy(float);assert np.isfinite(observed).all() and (observed>=0).all()
    d=observed-ps[0];norm=np.array([abs(d).mean(),np.sqrt(np.mean(d*d))])
    assert (norm<=np.array([.02,.025])*OFFICIAL[:2]+1e-6).all()
    predictions=np.array([expected_metrics(observed,q,values) for q in qs])
    baseline=np.array([expected_metrics(ps[0],q,values) for q in qs])
    changes=100*(predictions/baseline-1)
    np.testing.assert_allclose(changes,selected['model_metric_changes_pct'],rtol=1e-7,atol=1e-7)
    assert changes.max()<=.5 and np.min(-changes.mean(1))>.1
    record=dict(status='passed',candidate_sha256=sha(csv),data_shape=list(frame.shape),replayed_models=replays,
        frozen_baseline_sha256=hashes[0],first_trial_sha256=hashes[2],first_official_submission_id=feedback['submission_id'],
        model_expected_metrics=predictions.tolist(),model_expected_changes_pct=changes.tolist(),
        model_expected_mean_gains_pct=(-changes.mean(1)).tolist(),
        prediction_change_norms=norm.tolist(),maximum_relative_point_change=float(np.max(abs(d)/ps[0])),
        prior_sensitivity_models=2,independent_validation=False,
        all_new_metrics_are_estimates=True,new_official_result=None,
        backbone_training_this_step=False,gpu_distribution_calibration_this_step=True,
        validation_source_sha256=sha(Path(__file__)),portal_action=False)
    write(a.posterior/'SECOND_TRIAL_VERIFICATION.json',record);print(json.dumps(record),flush=True)
if __name__=='__main__':main()
