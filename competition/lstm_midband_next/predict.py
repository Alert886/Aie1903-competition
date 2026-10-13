"""Rebuild a frozen pure-family forecast from weights, never cached forecast input."""
import argparse
import numpy as np
import pandas as pd
from midband import ROOT,Data,load,infer
from evaluate_midband import frozen,prediction_path

def predict(origin=1728,device='cpu',seed='all'):
    f=frozen();seeds=[42,1903,2026] if seed=='all' else [int(seed)];out=[]
    for s in seeds:
        members=[]
        for weight,row in zip(f['ensemble']['weights'],f['selected']):
            if weight==0:continue
            model,bank=load(prediction_path(row,origin,s).with_name(f'step{row["steps"]:04}.pt'),origin,device)
            members.append(weight*infer(model,bank))
        out.append(sum(members))
    return np.mean(out,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--origin',type=int,default=1728);p.add_argument('--device',default='cpu')
    p.add_argument('--seed',default='all');p.add_argument('--output',required=True);a=p.parse_args()
    target=ROOT/a.output;assert not target.exists(),'Do not overwrite previously produced predictions'
    pred=predict(a.origin,a.device,a.seed);data=Data()
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[a.origin:a.origin+289].astype(str))
    frame.to_csv(target,index=False);print(target)
