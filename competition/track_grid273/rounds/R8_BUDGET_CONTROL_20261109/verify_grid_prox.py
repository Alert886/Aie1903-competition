"""Independent CPU replay of calibration probabilities and protected prox action."""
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
assert all(sha(ROOT/'inputs'/r['filename'])==r['sha256'] for r in records)
assert all(f.shape==(289,274) and f.columns.equals(frames[-1].columns) and f.timestamp.equals(frames[-1].timestamp) for f in frames)
ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);scale=scores[0]
y=np.load(ROOT/'results/support.npy',allow_pickle=False);n,k=y.shape;assert (n,k)==(78897,42)
report=json.loads((ROOT/'prox_guard_corrected/PROX_GUARD_REPORT.json').read_text());row=report['selected'];assert row
assert sha(ROOT/'grid_prox_guard.py')==report['source_sha256']
csv=ROOT/'prox_guard_corrected/grid273_R70_PROTECTED_PROX_V9.csv';frame=pd.read_csv(csv);assert sha(csv)==row['candidate_sha256']
assert frame.shape==(289,274) and frame.columns.equals(frames[-1].columns) and frame.timestamp.equals(frames[-1].timestamp)
p=frame.iloc[:,1:].to_numpy(float).ravel();assert np.isfinite(p).all() and (p>0).all()
masks=[y>0,y>=10000,y>=100000];inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
def risk(pred,q):
    e=abs(pred[:,None]-y);r=[np.sum(q*e)/n,np.sqrt(np.sum(q*e*e)/n)]
    for m in masks:r.append(100*np.sum(q*m*inv*e)/np.sum(q*m))
    return np.array(r)
qs=[];checks=[]
for name in ('balanced','sunday','native'):
    path=ROOT/f'results/posterior_{name}.npz'
    with np.load(path,allow_pickle=False) as z:params={key:z[key] for key in z.files}
    prior=params['prior'];freq=[np.sum(prior*m)/n for m in masks];direction=params['whitening']@params['dual']
    reconstructed=np.empty_like(prior)
    for start in range(0,n,4096):
        end=min(start+4096,n);values=y[start:end];pr=prior[start:end];iv=inv[start:end];fields=[]
        for pred,score in zip(ps[:,start:end],scores):
            e=abs(pred[:,None]-values);fields.extend([e/scale[0],e*e/scale[1]**2])
            for j,m in enumerate(masks):fields.append(m[start:end]*(100*e*iv-score[j+2])/(scale[j+2]*freq[j]))
        fields=np.stack(fields,-1);center=np.sum(pr[...,None]*fields,1)
        logits=np.log(pr)+np.einsum('nkj,j->nk',fields-center[:,None],direction)
        reconstructed[start:end]=softmax(logits,axis=1)
    np.testing.assert_allclose(reconstructed,params['probabilities'],rtol=1e-7,atol=1e-9)
    fitted=np.stack([risk(pred,reconstructed) for pred in ps]);error=float(abs(fitted/scores-1).max()*100);assert error<.1
    checks.append(dict(name=name,sha256=sha(path),maximum_score_fit_error_pct=error,probabilities_rebuilt_from_dual=True));qs.append(reconstructed)
    del params,prior,reconstructed
qs=np.stack(qs);w=np.array(row['affine_weights']);assert abs(w.sum()-1)<1e-12;affine=w@ps
d=np.array([[np.mean((a-b)**2) for b in ps] for a in ps]);c=.5*w@d@w
low=np.where(w>=0,scores[:,1]-.00005,scores[:,1]+.00005);high=np.where(w>=0,scores[:,1]+.00005,scores[:,1]-.00005)
interval=[float(np.sqrt(w@(low*low)-c)),float(np.sqrt(w@(high*high)-c))]
np.testing.assert_allclose(interval,row['affine_rmse_interval'],rtol=1e-13,atol=1e-6)
weights=qs.mean(0)/scale[0]
for j,m in enumerate(masks):
    frequency=np.sum(qs*m,axis=(1,2))/n;boost=row['mape_boost'] if j==0 else 1.
    weights+=np.mean(qs*m*inv*100*boost/(scale[j+2]*frequency[:,None,None]),axis=0)
order=np.argsort(y,axis=1,kind='stable');ys=np.take_along_axis(y,order,axis=1);sw=np.take_along_axis(weights,order,axis=1);cum=np.cumsum(sw,1);total=cum[:,-1]
lam=10**row['log_lambda'];derivative=lam*(ys-affine[:,None])+2*cum-total[:,None];index=np.sum(derivative<0,axis=1)
previous=np.take_along_axis(cum,np.maximum(index-1,0)[:,None],axis=1).ravel();previous[index==0]=0
knot=np.take_along_axis(ys,np.minimum(index,k-1)[:,None],axis=1).ravel();knot[index==k]=np.inf
rebuilt=np.minimum(np.maximum(np.minimum(affine+(total-2*previous)/lam,knot),np.minimum(affine,1)),affine)
np.testing.assert_allclose(p,rebuilt,rtol=1e-9,atol=1e-5)
delta_rms=float(np.sqrt(np.mean((p-affine)**2)));upper=interval[1]+delta_rms+1e-6
assert upper<scores[-1,1]-.00005;assert abs(upper-row['certified_rmse_upper'])<1e-5
risks=np.stack([risk(p,q) for q in qs]);risks[:,1]=upper
np.testing.assert_allclose(risks,row['expected_metrics_with_rmse_upper'],rtol=1e-9,atol=1e-5)
result=dict(status='passed',candidate_sha256=sha(csv),shape=list(frame.shape),calibration_checks=checks,
            proximal_action_independently_replayed=True,conditional_rmse_upper=upper,
            conditional_rmse_minimum_improvement_pct=100*(1-upper/scores[-1,1]),
            conditional_mae_upper=float(scores[-1,0]+abs(p-ps[-1]).mean()),delta_rms_from_affine=delta_rms,
            model_estimated_metrics=risks.tolist(),model_changes_pct_vs_v5=(100*(risks/scores[-1]-1)).tolist(),
            fixed_r70_composite_gain_pct=(100*(1-(risks/scale).mean(1)/np.mean(scores[-1]/scale))).tolist(),
            independent_validation=False,official_result=None,portal_action=False,source_sha256=sha(Path(__file__)),
            note='RMSE bound is conditional on scored-file identity and unchanged pooled scorer/targets. Other four metrics are model estimates, not website results. Calibration fit is not independent validation.')
(ROOT/'V9_INDEPENDENT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({key:result[key] for key in ('status','candidate_sha256','conditional_rmse_upper','conditional_mae_upper','model_estimated_metrics','fixed_r70_composite_gain_pct')}))
