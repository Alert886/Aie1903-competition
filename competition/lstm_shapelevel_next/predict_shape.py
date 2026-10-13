"""Reconstruct a frozen pure candidate from checkpoints, never forecast caches."""
import argparse
import numpy as np
import pandas as pd
from shapelevel import ROOT,Data,load,infer
from evaluate_shape import frozen,prediction_path

def predict(candidate='candidate0',origin=1728,device='cpu',seed='all'):
    row=next(r for r in frozen()['selected'] if r['id']==candidate)
    seeds=[42,1903,2026] if seed=='all' else [int(seed)]
    outputs=[]
    for s in seeds:
        model,bank=load(prediction_path(row,origin,s).with_name(f'step{row["steps"]:04}.pt'),origin,device)
        outputs.append(infer(model,bank))
    return np.mean(outputs,0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',default='candidate0');p.add_argument('--origin',type=int,default=1728);p.add_argument('--device',default='cpu');p.add_argument('--seed',default='all');p.add_argument('--output',required=True);a=p.parse_args()
    target=ROOT/a.output;assert not target.exists();data=Data();pred=predict(a.candidate,a.origin,a.device,a.seed)
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[a.origin:a.origin+289].astype(str));frame.to_csv(target,index=False);print(target)
