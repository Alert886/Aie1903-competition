"""Evaluate saved hypotheses on later scored files without refitting anything."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REF=ROOT.parent/'guarded_affine_weekday_20261109/references'
PRIOR=Path(r'C:\Users\poror\AppData\Local\Temp\aie1903-score-prior-diagnostic-20261112')

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def risk(p,y,q):
    e=abs(p[:,None]-y);inv=np.divide(1.,y,out=np.zeros_like(y),where=y>0)
    vals=[np.sum(e*q)/len(p),np.sqrt(np.sum(e*e*q)/len(p))]
    for threshold in (0,3e5,1e6):
        mask=y>0 if threshold==0 else y>=threshold
        vals.append(100*np.sum(q*mask*inv*e)/np.sum(q*mask))
    return np.array(vals)

def main():
    path=HERE/'results.json'
    if path.exists():raise FileExistsError(path)
    records=read(REF/'plan.json')['inputs'];p=np.stack([pd.read_csv(REF/'inputs'/r['filename'],index_col=0).to_numpy(float).ravel() for r in records])
    second=pd.read_csv(REF/'CELL30_20261108_SECOND_GUARDED.csv',index_col=0).to_numpy(float).ravel()
    w=read(ROOT/'affine_capacity/results.json')['weights'];affine=np.array([w[r['name']] for r in records])@p
    actual={'Relative_V2':np.array(next(r['metrics'] for r in records if r['name']=='Relative_V2')),
            'Second':np.array([419470.4158,863985.5115,33.3211,29.9891,25.5537])}
    forecasts={'Relative_V2':p[next(i for i,r in enumerate(records) if r['name']=='Relative_V2')],'Second':second,'affine_RMSE_reference':affine}
    names=[r['name'] for r in records];old=read(PRIOR/'inputs/scored_files.json')
    specs=[(PRIOR/'inputs/synthetic_support.npy',PRIOR/'results8',s) for s in (.35,.5,.75)]
    specs += [(PRIOR/f'stress/width_{width}/support.npy',PRIOR/f'stress/width_{width}',s) for width in (.8,1.25) for s in (.35,.75)]
    models=[];by_forecast={n:[] for n in forecasts}
    for sp,folder,share in specs:
        support=np.load(sp,allow_pickle=False)
        with np.load(folder/f'posterior_{share}.npz',allow_pickle=False) as bank:q=bank['probabilities'].copy()
        assert q.shape==support.shape and q.shape[0]==8670 and np.isfinite(q).all() and (q>=0).all()
        np.testing.assert_allclose(q.sum(1),1,atol=1e-10)
        fitted=np.stack([risk(p[names.index(r['name'])],support,q) for r in old]);scores=np.array([r['metrics'] for r in old])
        err=float(100*abs(fitted/scores-1).max());assert err<.02
        models.append({'source':str((folder/f'posterior_{share}.npz').relative_to(PRIOR)),'max_old_fit_error_pct':err,
                       'latent_zero_mass_pct':float(100*np.sum(q*(support==0))/len(q))})
        for n,f in forecasts.items():by_forecast[n].append(risk(f,support,q))
    result={'model_checks':models,'later_scored_predictions':{},'affine_hypotheses':np.array(by_forecast['affine_RMSE_reference']).tolist(),
            'affine_only_RMSE_is_conditionally_known':True,'new_calibration_fitted':False,'CSV_created':False,'official_submission':False}
    for n,a in actual.items():
        estimates=np.array(by_forecast[n]);result['later_scored_predictions'][n]={'actual':a.tolist(),'hypothesis_min':estimates.min(0).tolist(),
            'hypothesis_max':estimates.max(0).tolist(),'actual_outside_range':((a<estimates.min(0))|(a>estimates.max(0))).tolist(),
            'model_error_pct':(100*(estimates/a-1)).tolist()}
    result['affine_hypothesis_min']=np.array(result['affine_hypotheses']).min(0).tolist()
    result['affine_hypothesis_max']=np.array(result['affine_hypotheses']).max(0).tolist()
    result['interpretation']='All q/support are saved latent hypotheses, not observed labels or independent validation. No candidate or whole-goal performance qualification.'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'later':result['later_scored_predictions'],'affine_min':result['affine_hypothesis_min'],'affine_max':result['affine_hypothesis_max'],
        'latent_zero_mass_pct':[r['latent_zero_mass_pct'] for r in models]},ensure_ascii=False))

if __name__=='__main__':main()
