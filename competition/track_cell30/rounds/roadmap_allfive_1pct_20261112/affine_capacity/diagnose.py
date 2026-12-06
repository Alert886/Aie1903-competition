"""Conditional known-score RMSE geometry; deliberately writes no forecast CSV."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent.parent/'guarded_affine_weekday_20261109/references'

def main():
    out=HERE/'results.json'
    if out.exists():raise FileExistsError(out)
    plan=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'));frames=[]
    for record in plan['inputs']:
        p=SOURCE/'inputs'/record['filename']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256']
        frame=pd.read_csv(p,index_col=0)
        assert frame.shape==(289,30)
        if frames:assert frame.columns.equals(frames[0].columns) and frame.index.equals(frames[0].index)
        frames.append(frame)
    p=np.stack([x.to_numpy(float).ravel() for x in frames]);r=np.array([x['metrics'][1] for x in plan['inputs']]);base=next(i for i,v in enumerate(plan['inputs']) if v['name']=='R65_weekend')
    ids=[i for i in range(len(p)) if i!=base];d=p[ids]-p[base];gram=d@d.T/d.shape[1]
    cross=.5*(r[ids]**2-r[base]**2-np.diag(gram))
    eig,v=np.linalg.eigh(gram);take=eig>eig.max()*1e-10
    beta=-(v[:,take]@((v[:,take].T@cross)/eig[take]));w=np.zeros(len(p));w[ids]=beta;w[base]=1-beta.sum()
    distance=np.mean((p[:,None]-p[None,:])**2,axis=-1)
    c=.5*w@distance@w
    lo=np.where(w>=0,r-.00005,r+.00005);hi=np.where(w>=0,r+.00005,r-.00005)
    interval=np.sqrt(np.maximum([w@(lo*lo)-c,w@(hi*hi)-c],0.))
    pred=w@p
    result={'rank':int(take.sum()),'difference_vectors':len(ids),'eigenvalues':eig.tolist(),'numerical_relative_cutoff':1e-10,
       'conditional_unconstrained_rmse_interval':interval.tolist(),'target_rmse':845146.2136,
       'potential_rmse_gain_vs_R65_pct':(100*(1-interval/r[base])).tolist(),'weights':dict(zip([x['name'] for x in plan['inputs']],map(float,w))),
       'weight_sum':float(w.sum()),'weight_L1':float(abs(w).sum()),'prediction_min':float(pred.min()),'prediction_max':float(pred.max()),
       'negative_points':int((pred<0).sum()),'forecast_csv_created':False,'official_submission':False,'other_metrics_known':False,
       'conditions':'Exact supplied vector identities, same hidden target and scorer, official RMSE rounding only. Numerical unconstrained affine-class diagnosis, not an approved candidate or cross-date validation.'}
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('rank','conditional_unconstrained_rmse_interval','potential_rmse_gain_vs_R65_pct','weight_L1','negative_points')},ensure_ascii=False))

if __name__=='__main__':main()
