"""Maximum-entropy predictive calibration to owned aggregate portal feedback.

This models a distribution, not recovered hidden labels. Scored aggregate fitting
is not independent validation and does not guarantee candidate portal metrics.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp
from select_today_cell30 import sha,write,OFFICIAL,MASS,NAMES

SCORES=np.array([[422788.8227,865397.0187,34.8691,30.4317,25.5266],
 [420166.9372,857423.2306,35.8747,30.8867,25.6247],
 [424616.4613,867909.3473,34.7707,30.5812,25.7254],
 [420913.9280,853683.0441,37.1372,31.1870,25.7540]])

def support(study):
    fitted=json.loads((study/'frozen_bundle/selection/formal_parameters.json').read_text())['flow']
    with np.load(study/'frozen_bundle/origins/1728.npz') as z:p,q=z['reference'],z['quantiles']
    truth=pd.read_csv(study/'frozen_bundle/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    width=np.clip(np.log(np.maximum(q[18],1)/np.maximum(q[2],1))/2.56,.15,1.3)
    group=np.digitize(p,[300000,750000,1500000]);curves=np.stack([fitted['curves'][str(g)] for g in range(4)])
    adjustment=curves[group].transpose(2,0,1)
    empirical=p[None]*np.exp(np.clip(adjustment*width,-3.5,2))
    native=p[None]*np.clip(q/np.maximum(q[10],1),.02,7.5)
    values=np.clip(np.concatenate([native,empirical]),1,1.5*truth.max(0)[None,None])
    values=np.concatenate([values,np.zeros((1,289,30))]).reshape(43,-1).T.copy()
    return values

def posterior_metrics(pred,q,values):
    error=abs(pred.ravel()[:,None]-values);inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    result=[np.sum(q*error)/len(q),np.sqrt(np.sum(q*error**2)/len(q))]
    for threshold in (0,300000,1000000):
        mask=values>0 if threshold==0 else values>=threshold
        result.append(100*np.sum(q*error*inv*mask)/np.sum(q*mask))
    return np.array(result)

def fit_distribution(values,predictions,empirical_share,output):
    n,k=values.shape
    mass=np.r_[(1-empirical_share)*MASS,empirical_share*MASS,1e-8];mass/=mass.sum()
    prior=np.broadcast_to(mass,(n,k)).copy()
    inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    masks=[values>0,values>=300000,values>=1000000]
    frequency=np.array([(prior*m).sum()/n for m in masks])
    fields=[];target=[]
    for point,score in zip(predictions,SCORES):
        error=abs(point.ravel()[:,None]-values)
        fields += [error/OFFICIAL[0],error**2/OFFICIAL[1]**2]
        target += [score[0]/OFFICIAL[0],(score[1]/OFFICIAL[1])**2]
        for index,mask in enumerate(masks):
            fields.append(mask*(100*error*inv-score[index+2])/(OFFICIAL[index+2]*frequency[index]))
            target.append(0.)
    feature=np.stack(fields,axis=-1);target=np.array(target)
    center=np.sum(prior[...,None]*feature,axis=1)
    z=feature-center[:,None]
    covariance=np.einsum('nk,nki,nkj->ij',prior,z,z)/n
    eig,rotation=np.linalg.eigh(covariance)
    whitening=rotation/np.sqrt(np.maximum(eig,1e-12))[None]
    phi=np.einsum('nkd,di->nki',z,whitening)
    desired=(target-center.mean(0))@whitening
    pt=torch.tensor(phi,device='cuda',dtype=torch.float64)
    log_prior=torch.tensor(np.log(prior),device='cuda',dtype=torch.float64)
    desired_t=torch.tensor(desired,device='cuda',dtype=torch.float64)
    def dual(vector,ridge):
        v=torch.as_tensor(vector,device='cuda',dtype=torch.float64)
        logits=log_prior+pt@v;logz=torch.logsumexp(logits,dim=1)
        probs=torch.softmax(logits,dim=1)
        loss=logz.mean()-desired_t@v+.5*ridge*(v@v)
        grad=(probs[...,None]*pt).sum((0,1))/n-desired_t+ridge*v
        return float(loss),grad.cpu().numpy()
    # Check the implemented dual gradient independently before fitting.
    v=np.zeros(len(target));h=1e-5;gradient=dual(v,1e-6)[1];errors=[]
    for index in (0,5,10,19):
        shift=np.zeros_like(v);shift[index]=h
        numerical=(dual(v+shift,1e-6)[0]-dual(v-shift,1e-6)[0])/(2*h)
        errors.append(abs(numerical-gradient[index]))
    assert max(errors)<1e-4,errors
    stages=[]
    for ridge in (1e-5,1e-8):
        result=minimize(lambda x:dual(x,ridge),v,jac=True,method='L-BFGS-B',
            options=dict(maxiter=700,ftol=1e-12,gtol=1e-8,maxls=40));v=result.x
        stages.append(dict(ridge=ridge,success=bool(result.success),message=str(result.message),iterations=int(result.nit)))
    with torch.inference_mode():q=torch.softmax(log_prior+pt@torch.tensor(v,device='cuda'),dim=1).cpu().numpy()
    predicted=np.array([posterior_metrics(p,q,values) for p in predictions])
    relative=(predicted/SCORES-1)*100
    kl=float(np.mean(np.sum(q*np.log(np.maximum(q,1e-300)/prior),axis=1)))
    np.savez_compressed(output/f'posterior_share{empirical_share}.npz',probabilities=q,dual=v,whitening=whitening,
        target=target,prior_mass=mass,metric_predictions=predicted)
    record=dict(empirical_share=empirical_share,stages=stages,gradient_max_error=max(errors),
        maximum_metric_fit_error_pct=float(abs(relative).max()),metric_fit_errors_pct=relative.tolist(),
        predicted_scored_metrics=predicted.tolist(),kl_from_prior=kl,feature_covariance_eigenvalues=eig.tolist())
    del pt,log_prior,desired_t;torch.cuda.empty_cache()
    return q,record

def action(base,q,values):
    n=len(q);inv=np.divide(1.,values,out=np.zeros_like(values),where=values>0)
    mean=np.sum(q*values,1);second=np.sum(q*values**2,1)
    weight=q/OFFICIAL[0]
    for index,threshold in enumerate((0,300000,1000000)):
        mask=values>0 if threshold==0 else values>=threshold
        freq=np.sum(q*mask)/n
        weight+=q*mask*100*inv/(OFFICIAL[index+2]*freq)
    point=base.ravel().copy()
    for _ in range(15):
        rms=np.sqrt(max(np.mean(point*point-2*point*mean+second),1.))
        low=.88*base.ravel();high=1.12*base.ravel()
        for j in range(26):
            mid=(low+high)/2
            derivative=np.sum(weight*np.where(mid[:,None]>=values,1.,-1.),axis=1)+(mid-mean)/(OFFICIAL[1]*rms)
            derivative+=.02*(mid/base.ravel()-1)/base.ravel()
            high=np.where(derivative>0,mid,high);low=np.where(derivative>0,low,mid)
        point=(low+high)/2
    return point.reshape(base.shape)

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--trial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False);torch.set_num_threads(4);assert torch.cuda.is_available()
    paths=[a.study/'frozen_bundle/CELL30_FROZEN_OVERALL_RESEARCH.csv',a.trial/'CELL30_SUBSTANTIAL_RESEARCH.csv',
        a.trial/'CELL30_TODAY_GUARDED_TRIAL.csv',a.trial/'cell30_R65_SEVEN_FAMILY_GRAND_PARETO_WEEKEND_ADAPTED.csv']
    frames=[pd.read_csv(path) for path in paths];predictions=[f.iloc[:,1:].to_numpy(float) for f in frames]
    assert all(f.columns.equals(frames[0].columns) and f.timestamp.equals(frames[0].timestamp) for f in frames)
    feedback=json.loads((a.trial/'FIRST_OFFICIAL_FEEDBACK_20261107.json').read_text())
    np.testing.assert_array_equal(SCORES[2],[feedback['metrics'][name] for name in NAMES])
    values=support(a.study);np.save(a.output/'synthetic_support.npy',values)
    models=[];records=[];actions=[]
    for share in (.5,.75):
        q,record=fit_distribution(values,predictions,share,a.output);models.append(q);records.append(record)
        print('CALIBRATION',json.dumps(record),flush=True)
        actions.append(action(predictions[0],q,values))
    reliable=all(record['maximum_metric_fit_error_pct']<.1 for record in records)
    base=predictions[0];ds=[p-base for p in actions]
    proposal=dict(mean=.5*(ds[0]+ds[1]))
    same_sign=ds[0]*ds[1]>=0
    proposal['consensus']=np.where(same_sign,np.sign(ds[0])*np.minimum(abs(ds[0]),abs(ds[1])),0.)
    rows=[]
    for name,delta in proposal.items():
        for strength in (.25,.5,.75,1.):
            d=strength*delta;norm=np.array([abs(d).mean(),np.sqrt(np.mean(d*d))])
            factor=min(1.,float(np.min(np.array([.02,.025])*OFFICIAL[:2]/np.maximum(norm,1e-12))))
            pred=base+factor*d
            risks=np.array([posterior_metrics(pred,q,values) for q in models])
            comparisons=np.array([posterior_metrics(base,q,values) for q in models])
            changes=100*(risks/comparisons-1);gains=-changes.mean(1)
            eligible=bool(reliable and min(gains)>.1 and changes.max()<=.5)
            label=f'{name}_{strength}';np.save(a.output/f'{label}_prediction.npy',pred)
            row=dict(label=label,kind=name,strength=strength,budget_shrink=factor,
                model_metric_changes_pct=changes.tolist(),model_composite_gains_pct=gains.tolist(),
                worst_model_gain_pct=float(min(gains)),max_model_metric_regression_pct=float(changes.max()),eligible=eligible)
            rows.append(row);print('ACTION',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_model_gain_pct'],default=None)
    report=dict(model_fits=records,proposals=rows,selected=selected,scored_metric_targets=SCORES.tolist(),
        source_files_sha256={path.name:sha(path) for path in paths},source_sha256=sha(Path(__file__)),
        model='Per-point maximum-relative-entropy tilting of prior predictive support to match owned aggregate feedback. It does not reveal hidden point labels.',
        limitations='Aggregate fit is calibration, not independent validation. Expected improvements are model estimates, not portal results; matching four scored files does not guarantee new forecasts.',
        official_result=None,portal_action=False)
    if selected:
        pred=np.load(a.output/f'{selected["label"]}_prediction.npy');frame=frames[0].copy();frame[frame.columns[1:]]=pred
        csv=a.output/'CELL30_SECOND_SCORE_CALIBRATED.csv';frame.to_csv(csv,index=False,float_format='%.10f')
        check=pd.read_csv(csv);np.testing.assert_allclose(check.iloc[:,1:],pred,rtol=1e-14,atol=1e-8)
        assert np.isfinite(pred).all() and (pred>0).all();report['candidate_sha256']=sha(csv)
    write(a.output/'SCORE_CONSTRAINED_POSTERIOR_REPORT.json',report)
    print('SELECTED',None if selected is None else selected['label'],flush=True)
if __name__=='__main__':main()
