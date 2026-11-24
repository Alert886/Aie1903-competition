from pathlib import Path
import os,json
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;OLD=P.parent/'all5_1pct_and_rank1_20261114'
OS=[625,861,1150,1439,1728];EVAL=[861,1150,1439];H=289;G=273


def load():
    frame=pd.read_csv(P/'inputs/weekday_train.csv');y=frame.iloc[:,1:].to_numpy(float)
    team=dict(np.load(P/'inputs/forecast_team.npz'));native=dict(np.load(P/'inputs/native_mixture.npz'));balanced=dict(np.load(P/'inputs/balanced_parent.npz'))
    return frame,y,team,native,balanced


def score(y,p):
    e=abs(y-p)
    return np.array([e.mean(),np.sqrt((e*e).mean()),*[100*np.mean(e[m]/y[m]) for m in [y>0,y>=1e4,y>=1e5]]])


def resolved(o):
    chosen={}
    for s in OS:
        if s>=o:break
        for h in range(min(H,o-s)):chosen[s+h]=(s,h)
    ix=sorted(chosen)
    return ix,[chosen[t] for t in ix]


def summarize(preds,y,team,balanced,arms):
    out={};yy=np.concatenate([y[o-290:o-290+H] for o in EVAL]);b=np.concatenate([balanced[f'p_{o}'] for o in EVAL]);g=np.concatenate([team[f'{o}_GPU1'] for o in EVAL])
    for arm in arms:
        row={}
        for o in EVAL:
            yt=y[o-290:o-290+H];m=score(yt,preds[f'{arm}_{o}']);row[str(o)]={'metrics':m.tolist(),'gain_balanced_pct':(100*(1-m/score(yt,balanced[f'p_{o}']))).tolist(),'gain_gpu1_pct':(100*(1-m/score(yt,team[f'{o}_GPU1']))).tolist()}
        pp=np.concatenate([preds[f'{arm}_{o}'] for o in EVAL]);m=score(yy,pp);gb=100*(1-m/score(yy,b));gg=100*(1-m/score(yy,g));row['pooled']={'metrics':m.tolist(),'gain_balanced_pct':gb.tolist(),'gain_gpu1_pct':gg.tolist(),'all_five_better_balanced':bool((gb>1e-6).all()),'all_five_better_gpu1':bool((gg>1e-6).all())};out[arm]=row
        print(arm,json.dumps(row['pooled']),flush=True)
    return out
