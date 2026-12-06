"""Existing DEV coarse-trajectory timing diagnostic; no new model or CONF."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent


def hard_banded_cost(a,b,band=1):
    # Arrays cells x 24. Only an explanatory oracle alignment, never deployed.
    n,t=a.shape
    state=np.full((n,t+1,t+1),np.inf)
    state[:,0,0]=0
    for i in range(1,t+1):
        for j in range(max(1,i-band),min(t,i+band)+1):
            state[:,i,j]=(a[:,i-1]-b[:,j-1])**2+np.minimum(
                state[:,i-1,j-1],np.minimum(state[:,i-1,j],state[:,i,j-1]))
    return state[:,-1,-1]


def main():
    train=PROJECT/"lstm_scratch/data/cell_217_train.csv"
    # Highest DEV1008 +289 =1297 rows; never reads later labels.
    values=pd.read_csv(train,nrows=1297).iloc[:,1:].to_numpy(np.float64)
    rows=[]
    for origin in [720,864,1008]:
        path=PROJECT/f"lstm_paired_sampling_20261020/runs/final/iid_zero/normal/equal_average/{origin}.npy"
        p=np.load(path,allow_pickle=False)
        scale=np.log1p(values[:origin]).std(0).clip(.1,None)
        truth=np.log1p(values[origin:origin+288]).reshape(24,12,217).mean(1).T/scale[:,None]
        pred=np.log1p(p[:288]).reshape(24,12,217).mean(1).T/scale[:,None]
        diagonal=((pred-truth)**2).sum(1)
        aligned=hard_banded_cost(pred,truth,1)
        assert (aligned<=diagonal+1e-10).all()
        rows.append(dict(origin=origin,source_prediction=path.relative_to(PROJECT).as_posix(),
            source_prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            coarse_diagonal_MSE=float(diagonal.mean()/24),oracle_band1_MSE=float(aligned.mean()/24),
            oracle_cost_reduction_percent=float(100*(1-aligned.sum()/diagonal.sum())),
            cells_reduced_more_than_10percent=int((aligned<.9*diagonal).sum()),
            total_cells=217))
    report=dict(purpose="Existing DEV diagnostic before new training registration",
        no_new_model=True,no_new_CONF=True,block=12,band=1,
        caveat="Oracle warping is guaranteed no worse because the diagonal path is available; it is not an attainable forecast improvement or official metric.",
        rows=rows)
    (ROOT/"research/alignment_diagnostic.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
