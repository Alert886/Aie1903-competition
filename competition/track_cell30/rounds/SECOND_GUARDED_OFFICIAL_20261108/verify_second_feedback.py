"""CPU reconstruction and conditional exact RMSE check for the second file."""
import hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
ROOT=Path(__file__).parent;STAGE=ROOT/'after_v2'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
records=json.loads((STAGE/'inputs/scored_files.json').read_text());assert len(records)==9
frames=[pd.read_csv(STAGE/'inputs'/r['filename']) for r in records]
assert [sha(STAGE/'inputs'/r['filename']) for r in records]==[r['sha256'] for r in records]
ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records])
official=json.loads((ROOT/'RELATIVE_V2_OFFICIAL_FEEDBACK_20261108.json').read_text(encoding='utf-8'))
np.testing.assert_array_equal(scores[-1],list(official['metrics'].values()))
report=json.loads((STAGE/'native_guarded_anchored/NATIVE_GUARDED_REPORT.json').read_text());row=report['selected']
assert not row['native_correction_used'] and row['target_strength']==0
path=STAGE/'native_guarded_anchored/CELL30_20261108_SECOND_GUARDED.csv';assert sha(path)==row['candidate_sha256']
frame=pd.read_csv(path);assert frame.shape==(289,31) and frame.columns.equals(frames[-1].columns) and frame.timestamp.equals(frames[-1].timestamp)
p=frame.iloc[:,1:].to_numpy(float).ravel();assert np.isfinite(p).all() and (p>0).all()
w=np.array(row['affine_weights']);assert abs(w.sum()-1)<1e-12
np.testing.assert_allclose(p,w@ps,rtol=1e-13,atol=1e-7)
distances=np.array([[np.mean((a-b)**2) for b in ps] for a in ps])
gram=(scores[:,1,None]**2+scores[None,:,1]**2-distances)/2
assert np.linalg.eigvalsh(gram).min()>-2000
center=float(np.sqrt(w@gram@w));correction=.5*w@distances@w
lo=np.where(w>=0,scores[:,1]-.00005,scores[:,1]+.00005);hi=np.where(w>=0,scores[:,1]+.00005,scores[:,1]-.00005)
interval=[float(np.sqrt(w@(lo*lo)-correction)),float(np.sqrt(w@(hi*hi)-correction))]
np.testing.assert_allclose(interval,row['affine_rmse_interval'],rtol=1e-13,atol=1e-6)
assert interval[1]<scores[-1,1] and interval[1]<scores[-2,1]
specs=[]
for width,shares in ((1.,(.35,.5,.75)),(.8,(.35,.75)),(1.25,(.35,.75))):
    for share in shares:specs.append((STAGE/f'results/width_{width}/support.npy',STAGE/f'results/width_{width}/posterior_{share}.npz'))
for transform in ('raw','log'):
    for share in (.1,.25):specs.append((STAGE/f'native_guarded_anchored/{transform}/support.npy',STAGE/f'native_guarded_anchored/{transform}/posterior_{share}.npz'))
def metric(pred,y,q):
    e=abs(pred[:,None]-y);inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    result=[np.sum(e*q)/len(pred),np.sqrt(np.sum(e*e*q)/len(pred))]
    for threshold in (0,300000,1000000):
        m=y>0 if threshold==0 else y>=threshold
        result.append(100*np.sum(q*m*inv*e)/np.sum(q*m))
    return np.array(result)
models=[];checks=[]
for sp,pp in specs:
    y=np.load(sp,allow_pickle=False)
    with np.load(pp,allow_pickle=False) as z:params={k:z[k] for k in z.files}
    prior=np.broadcast_to(params['prior_mass'],y.shape);inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    masks=[y>0,y>=300000,y>=1000000];frequencies=[np.sum(prior*m)/len(prior) for m in masks]
    fields=[]
    for point,score in zip(ps,scores):
        e=abs(point[:,None]-y);fields.extend([e/scores[-1,0],e*e/scores[-1,1]**2])
        for j,m in enumerate(masks):fields.append(m*(100*e*inv-score[j+2])/(scores[-1,j+2]*frequencies[j]))
    f=np.stack(fields,-1);c=np.sum(prior[...,None]*f,1)
    q=softmax(np.log(prior)+np.einsum('nkd,di,i->nk',f-c[:,None],params['whitening'],params['dual']),axis=1)
    np.testing.assert_allclose(q,params['probabilities'],rtol=1e-8,atol=1e-10)
    fitted=np.stack([metric(point,y,q) for point in ps]);err=float(abs(fitted/scores-1).max()*100);assert err<.02
    risk=metric(p,y,q);risk[1]=interval[1];models.append(risk)
    checks.append(dict(parameters=str(pp.relative_to(ROOT)),sha256=sha(pp),maximum_fit_error_pct=err,probabilities_reconstructed=True))
    del fields,f,c,prior
models=np.stack(models);np.testing.assert_allclose(models,row['expected_metrics_with_rmse_upper'],rtol=1e-9,atol=1e-5)
changes=100*(models/scores[-1]-1);gains=-changes.mean(1);assert gains.min()>.1 and changes.max()<.5
target=Path('E:/aie1903/CELL30_20261108_SECOND_GUARDED.csv')
if target.exists():assert sha(target)==sha(path)
else:shutil.copyfile(path,target)
record=dict(status='passed',filename=target.name,local_path=str(target),sha256=sha(path),conditional_official_rmse_interval=interval,
            conditional_rmse_gain_pct=100*(1-interval[1]/scores[-1,1]),affine_weights=w.tolist(),input_hashes=[r['sha256'] for r in records],
            probability_checks=checks,model_metric_min=models.min(0).tolist(),model_metric_max=models.max(0).tolist(),
            estimated_mean_gain_pct_range=[float(gains.min()),float(gains.max())],model_changes_pct=changes.tolist(),
            native_new_training_correction_used=False,new_full_weight_runs_checked=8,new_tree_model_runs_checked=12,
            independent_validation=False,official_result=None,portal_action=False,
            note='New training failed to improve selection; final recommendation is nine-scored-file affine fusion. RMSE identity is conditional on exact file identity and unchanged labels/scorer. Four other metrics remain model estimates.',
            source_sha256=sha(Path(__file__)))
(ROOT/'SECOND_FEEDBACK_VERIFICATION_20261108.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:record[k] for k in ('status','filename','sha256','conditional_official_rmse_interval','conditional_rmse_gain_pct','model_metric_min','model_metric_max','estimated_mean_gain_pct_range')}))
