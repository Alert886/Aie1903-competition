from pathlib import Path
import os,sys,json
os.environ['OPENBLAS_NUM_THREADS']='1'
P=Path(__file__).resolve().parent
PREV=P.parent/'peak_repair_20261115'
sys.path.insert(0,str(PREV))
import numpy as np
import pandas as pd
from asymmetric import OLD,OS,H,EVAL,resolved,score,masses,middle
from risk_veto import features


def load():
    y=pd.read_csv(OLD/'inputs/weekday.csv').iloc[:,1:].to_numpy(float)
    bank=dict(np.load(OLD/'inputs/parent_native.npz'))
    r=np.load(PREV/'r65_pure_inputs.npz');r65={o:r[str(o)] for o in OS}
    anchor=dict(np.load(PREV/'final_candidate_predictions.npz'))
    raw=dict(np.load(PREV/'peak_event_probability.npz'))
    return y,bank,r65,anchor,raw


def summarize(preds,bank,y,anchor,arms):
    result={}
    yy=np.concatenate([y[o-290:o-290+H] for o in EVAL])
    bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL])
    aa=np.concatenate([anchor[f'balanced_event_calibration_{o}'] for o in EVAL])
    for arm in arms:
        out={}
        for o in EVAL:
            yt=y[o-290:o-290+H];p=preds[f'{arm}_{o}'];base=bank[f'latest_{o}'];a=anchor[f'balanced_event_calibration_{o}']
            out[str(o)]={'metrics':score(yt,p).tolist(),'gain_parent_pct':(100*(1-score(yt,p)/score(yt,base))).tolist(),'gain_previous_pct':(100*(1-score(yt,p)/score(yt,a))).tolist()}
        p=np.concatenate([preds[f'{arm}_{o}'] for o in EVAL]);m=score(yy,p);gp=100*(1-m/score(yy,bb));ga=100*(1-m/score(yy,aa))
        out['pooled']={'metrics':m.tolist(),'gain_parent_pct':gp.tolist(),'gain_previous_pct':ga.tolist(),'all_five_better_than_previous':bool(np.all(ga>1e-6)),'all_five_better_than_parent':bool(np.all(gp>1e-6))}
        result[arm]=out;print(arm,json.dumps(out['pooled']),flush=True)
    return result
