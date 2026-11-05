"""Replay the saved eight-expert Cell30 bank for the archived forecast origins.

The anchor and quantiles are cached upstream forecasts, not new-date inference.
The accompanying LoRA archive holds actual trained adapters for regeneration.
"""
from pathlib import Path
import hashlib,json
import numpy as np

H=289
ORIGINS=(336,625,861,1150,1439,1728)
PRIMARY=(861,1150,1439)
METHODS=('raw_risk','log_joint','raw_long','raw_risk_absolute')
METRICS=('MAE','RMSE','MAPE','MAPE_ge_300000','MAPE_ge_1000000')
LEVELS=np.array([.01,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99])

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify_manifest(root):
    root=Path(root);entries=read(root/'manifest.json')
    for name,item in entries.items():
        p=root/name
        assert p.resolve().is_relative_to(root.resolve())
        assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],name
    return len(entries)

def metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    assert y.shape==p.shape and np.isfinite(p).all() and (p>=0).all()
    e=abs(p-y)
    return np.array([e.mean(),np.sqrt(np.mean(e*e)),*[100*np.mean(e[m]/y[m]) for m in [y>0,y>=3e5,y>=1e6]]])

def predict(root,origin=1728):
    assert origin in ORIGINS
    folder=Path(root)/f'origins/{origin}';p=np.load(folder/'reference.npy')
    model=read(folder/'meta_parameters.json');theta=np.array(model['theta'])
    prior=model['prior_origins'];assert model['origin']==origin and all(s+H<=origin for s in prior)
    assert model['max_label']==(max(prior)+H-1 if prior else None)
    assert theta.shape==(24,) and (theta>=-1e-8).all() and (theta<=2+1e-8).all()
    assert (theta.reshape(8,3).sum(0)<=2+1e-6).all()
    mass=np.diff(np.r_[0,(LEVELS[:-1]+LEVELS[1:])/2,1]);deltas=[]
    for method in METHODS:
        q=np.load(folder/f'{method}_quantiles.npy')
        qr=np.load(folder/('log_reference_quantiles.npy' if method=='log_joint' else 'raw_reference_quantiles.npy'))
        for v in [q,qr]:
            assert v.shape==(21,H,30) and np.isfinite(v).all() and (np.diff(v,axis=0)>=-1e-8).all()
        deltas.append(.25*np.clip(q[10]-qr[10],-.2*p,.2*p))
        deltas.append(.1*np.clip(np.sum(mass[:,None,None]*(q-qr),axis=0),-.5*p,.5*p))
    expected_order=[m+'_'+k for m in METHODS[:3] for k in ['median','mean']]+['absolute_median','absolute_mean']
    assert model['teacher_order']==expected_order
    low=1-1/(1+np.exp(-np.log(p/3e5)/.3));high=1/(1+np.exp(-np.log(p/1e6)/.3))
    gates=np.stack([low,1-low-high,high],-1)
    x=(np.stack(deltas,-1)[...,None]*gates[...,None,:]).reshape(H,30,24)
    result=np.maximum(p+x@theta,1)
    assert np.isfinite(result).all() and np.max(abs(result-p)/p)<=.1+1e-7
    return result

def main():
    import argparse,pandas as pd
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    root=Path(args.bundle);verify_manifest(root)
    template=pd.read_csv(root/'cell_30_test.csv');assert template.shape==(H,31)
    template.iloc[:,1:]=predict(root);template.to_csv(args.output,index=False,float_format='%.10f')
    print(json.dumps(dict(output=args.output,rows=H,columns=31,automatic_submission=False)))

if __name__=='__main__':main()
