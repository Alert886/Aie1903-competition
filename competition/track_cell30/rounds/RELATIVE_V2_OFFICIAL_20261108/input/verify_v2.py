"""CPU-only reconstruction of seven distributions and the two V2 forecasts."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT=Path(__file__).parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
records=json.loads((ROOT/'inputs/scored_files.json').read_text())
frames=[pd.read_csv(ROOT/'inputs'/r['filename']) for r in records]
assert [sha(ROOT/'inputs'/r['filename']) for r in records]==[r['sha256'] for r in records]
ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);s=np.array([r['metrics'] for r in records]);base=ps[-1]
specs=[(ROOT/'inputs/synthetic_support.npy',ROOT/'results8',share) for share in (.35,.5,.75)]
specs.extend((ROOT/f'stress/width_{width}/support.npy',ROOT/f'stress/width_{width}',share) for width in (.8,1.25) for share in (.35,.75))
models=[];fit_checks=[]
def risk(p,y,q):
    e=abs(p[:,None]-y);inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    v=[np.sum(e*q)/len(p),np.sqrt(np.sum(e*e*q)/len(p))]
    for threshold in (0,300000,1000000):
        m=y>0 if threshold==0 else y>=threshold
        v.append(100*np.sum(q*m*inv*e)/np.sum(q*m))
    return np.array(v)
for sp,folder,share in specs:
    y=np.load(sp,allow_pickle=False);path=folder/f'posterior_{share}.npz'
    with np.load(path,allow_pickle=False) as z:params={k:z[k] for k in z.files}
    prior=np.broadcast_to(params['prior_mass'],y.shape)
    inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    masks=[y>0,y>=300000,y>=1000000];freq=[np.sum(prior*m)/len(prior) for m in masks]
    fields=[]
    for p,score in zip(ps,s):
        e=abs(p[:,None]-y);fields.extend([e/s[-1,0],e*e/s[-1,1]**2])
        for j,m in enumerate(masks):fields.append(m*(100*e*inv-score[j+2])/(s[-1,j+2]*freq[j]))
    features=np.stack(fields,-1);center=np.sum(prior[...,None]*features,1)
    q=softmax(np.log(prior)+np.einsum('nkd,di,i->nk',features-center[:,None],params['whitening'],params['dual']),axis=1)
    np.testing.assert_allclose(q,params['probabilities'],rtol=1e-8,atol=1e-10)
    fit=np.stack([risk(p,y,q) for p in ps]);err=float(abs(fit/s-1).max()*100);assert err<.02
    models.append((y,q));fit_checks.append(dict(parameters=str(path.relative_to(ROOT)),sha256=sha(path),max_fit_error_pct=err))
    del fields,features,center,prior

results=[]
for folder,reportname,csvname in [('robust_affine','ROBUST_AFFINE_REPORT.json','CELL30_20261108_ROBUST_V2.csv'),
                                   ('nonlinear_search','NONLINEAR_SEARCH_REPORT.json','CELL30_20261108_RELATIVE_V2.csv')]:
    report=json.loads((ROOT/folder/reportname).read_text());row=report['selected']
    source=ROOT/('search_robust_affine.py' if folder=='robust_affine' else 'search_nonlinear.py')
    assert sha(source)==report['source_sha256']
    path=ROOT/folder/csvname;frame=pd.read_csv(path)
    assert frame.shape==(289,31) and frame.columns.equals(frames[-1].columns) and frame.timestamp.equals(frames[-1].timestamp)
    p=frame.iloc[:,1:].to_numpy(float).ravel();assert np.isfinite(p).all() and (p>0).all()
    assert sha(path)==row['csv_sha256'];np.testing.assert_allclose(p,np.load(ROOT/folder/(row['label']+'.npy')).ravel(),rtol=1e-14,atol=1e-8)
    metrics=np.stack([risk(p,y,q) for y,q in models]);record=dict(filename=csvname,sha256=sha(path),kind=row['kind'])
    if row['kind']=='affine':
        w=np.array(row['affine_weights']);assert abs(w.sum()-1)<1e-12
        np.testing.assert_allclose(p,w@ps,rtol=1e-13,atol=1e-7)
        d=np.array([[np.mean((a-b)**2) for b in ps] for a in ps]);c=.5*w@d@w
        lo=np.where(w>=0,s[:,1]-.00005,s[:,1]+.00005);hi=np.where(w>=0,s[:,1]+.00005,s[:,1]-.00005)
        interval=[float(np.sqrt(w@(lo*lo)-c)),float(np.sqrt(w@(hi*hi)-c))]
        np.testing.assert_allclose(interval,row['rmse_interval'],rtol=1e-13,atol=1e-6)
        metrics[:,1]=np.mean(interval);record['conditional_official_rmse_interval']=interval
        record['affine_forecast_independently_reconstructed']=True
    else:
        trust=row['action_trust'];weights=np.array(row['objective_weights']);acts=[]
        for y,q in models[:3]:
            inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0);mean=np.sum(q*y,1);second=np.sum(q*y*y,1)
            absolute=q*weights[0]/s[-1,0]
            for j,threshold in enumerate((0,300000,1000000)):
                mask=y>0 if threshold==0 else y>=threshold;freq=np.sum(q*mask)/len(q)
                absolute+=q*mask*inv*100*weights[j+2]/(s[-1,j+2]*freq)
            point=base.copy()
            for _ in range(18):
                rms=np.sqrt(max(np.mean(point*point-2*point*mean+second),1))
                low=(1-trust)*base;high=(1+trust)*base
                for _ in range(25):
                    mid=(low+high)/2
                    derivative=np.sum(absolute*np.where(mid[:,None]>=y,1.,-1.),1)+weights[1]*(mid-mean)/(s[-1,1]*rms)
                    derivative+=.005*(mid/base-1)/base
                    high=np.where(derivative>0,mid,high);low=np.where(derivative>0,low,mid)
                point=(low+high)/2
            acts.append(point)
        acts=np.stack(acts);np.testing.assert_allclose(acts,np.load(ROOT/folder/f'actions_{row["action_index"]}.npy'),rtol=1e-8,atol=.1)
        ds=acts-base;same=(ds.min(0)>0)|(ds.max(0)<0);delta=np.where(same,np.sign(ds[0])*np.min(abs(ds),0),0.)
        reconstructed=base+row['strength']*delta
        np.testing.assert_allclose(p,reconstructed,rtol=1e-8,atol=.1)
        record['nonlinear_actions_independently_reconstructed']=True
        record['rmse_is_estimated']=True
    np.testing.assert_allclose(metrics,row['expected_metrics'],rtol=1e-9,atol=1e-5)
    changes=100*(metrics/s[-1]-1);gains=-changes.mean(1)
    assert changes.max()<=.1 and gains.min()>.3
    record.update(model_metrics=metrics.tolist(),model_changes_pct=changes.tolist(),mean_gain_pct_range=[float(gains.min()),float(gains.max())],
                  estimated_metric_min=metrics.min(0).tolist(),estimated_metric_max=metrics.max(0).tolist(),
                  mean_absolute_change=float(abs(p-base).mean()),rms_change=float(np.sqrt(np.mean((p-base)**2))),
                  max_point_relative_change=float(np.max(abs(p-base)/base)),official_result=None)
    results.append(record)
out=dict(status='passed',fit_checks=fit_checks,candidates=results,model_assumptions=7,independent_validation=False,
         backbone_training_this_step=False,gpu_calibration_models_fitted_this_round=12,
         note='All seven distributions reconstructed on CPU from dual parameters. Forecasts also replayed independently. Model risk estimates are not competition scores. Affine RMSE requires exact input identities and unchanged labels/scorer.',
         source_sha256=sha(Path(__file__)))
(ROOT/'VERIFICATION_V2_20261108.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status=out['status'],candidates=[{k:r[k] for k in ('filename','sha256','mean_gain_pct_range','estimated_metric_min','estimated_metric_max','max_point_relative_change')} for r in results])))
