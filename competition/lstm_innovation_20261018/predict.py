"""Rebuild a deterministic research prediction from its raw-only saved model."""
import argparse
import numpy as np
import pandas as pd
from innovation import ROOT,Data,predict_model,check_registration,sha,read_json

def reconstruct(candidate,origin):
    folder=ROOT/'runs/final'/candidate/str(origin)
    record=read_json(folder/'complete.json');assert sha(folder/'model.npz')==record['model_sha256']
    with np.load(folder/'model.npz',allow_pickle=False) as f:model={k:f[k] for k in f.files}
    return predict_model(model)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='candidate0',choices=['candidate0','candidate1'])
    p.add_argument('--origin',type=int,default=1728);p.add_argument('--output',required=True);a=p.parse_args()
    check_registration();data=Data();pred=reconstruct(a.candidate,a.origin);target=ROOT/a.output
    assert not target.exists(),'Choose a new output path; existing files are preserved'
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[a.origin:a.origin+289].astype(str))
    target.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(target,index=False);print(target)
