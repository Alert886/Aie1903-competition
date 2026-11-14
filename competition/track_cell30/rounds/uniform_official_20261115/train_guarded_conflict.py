"""Isolate capacity and past-only early stopping after failed full-training transfer."""
from pathlib import Path
import argparse
import json,time
import numpy as np
import pandas as pd
import torch
from train_conflict import features,train
from cdf_joint import OS,H,EVAL,resolved,score
P=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--validation-rows',type=int,default=144);parser.add_argument('--grid',action='store_true');args=parser.parse_args()
    stem='grid_day' if args.grid else ('guarded_day' if args.validation_rows==288 else 'guarded_conflict')
    y=pd.read_csv(P/'inputs/weekday.csv').iloc[:,1:].to_numpy(np.float32);bank=np.load(P/'inputs/parent_native.npz');fb={o:features(o,bank,y[:o-290]) for o in OS}
    if args.grid:
        extra=np.load(P/'inputs/grid_forecast_features.npz')
        fb={o:(np.concatenate([fb[o][0],extra[f'x_{o}']],axis=-1),fb[o][1]) for o in OS}
    config={'architecture_ablation':['mlp','linear'],'optimizer':'mgda','validation':f'last {args.validation_rows} resolved rows before each outer forecast, never included in training','grid_forecast_features':args.grid,
            'checkpoints':[0,20,60,120],'selection':'maximize minimum of five validation gains; require each >0.0001%; otherwise exact frozen parent',
            'reason':'full-prefix training improved all losses by 2-6% but future windows regressed; isolate excessive capacity/checkpoint selection',
            'unchanged':'same features, update rule, bounds, seed, final 0.5 shrinkage as paired conflict experiment'}
    (P/f'{stem}_plan.json').write_text(json.dumps(config,indent=2));preds={};fits={};start=time.time()
    for o in EVAL+[1728]:
        ix,ch=resolved(o);ix=np.array(ix);cut=o-args.validation_rows;tr=ix<cut
        X=np.stack([fb[s][0][h] for s,h in ch]);B=np.stack([fb[s][1][h] for s,h in ch]);Y=y[ix-290];d=X.shape[-1]
        assert ix[tr].max()<cut and ix[~tr].max()<o
        for kind in ['mlp','linear']:
            pred,info,state,mu,sd=train('mgda',X[tr].reshape(-1,d),B[tr].ravel(),Y[tr].ravel(),fb[o][0].reshape(-1,d),fb[o][1].ravel(),kind=kind,
                validation=(X[~tr].reshape(-1,d),B[~tr].ravel(),Y[~tr].ravel()))
            if info['selected_step']==0:pred=bank[f'latest_{o}'].copy()
            preds[f'{kind}_{o}']=pred.reshape(H,30);fits[f'{kind}_{o}']=dict(info,train_max_target=int(ix[tr].max()),validation_min_target=int(ix[~tr].min()),validation_max_target=int(ix[~tr].max()))
            print(o,kind,'selected',info['selected_step'],'validation',info['validation_checkpoints'],'secs',round(time.time()-start,1),flush=True)
            target=P/f'{stem}_models';target.mkdir(exist_ok=True);torch.save({'state':state,'mean':mu,'scale':sd},target/f'{kind}_{o}.pt')
    results={'config':config,'fits':fits,'candidates':{}}
    yy=np.concatenate([y[o-290:o-290+H].astype(float) for o in EVAL]);bb=np.concatenate([bank[f'latest_{o}'] for o in EVAL]);baseline=score(yy,bb)
    for kind in ['mlp','linear']:
        rows={}
        for o in EVAL:
            yt=y[o-290:o-290+H].astype(float);m=score(yt,preds[f'{kind}_{o}']);mb=score(yt,bank[f'latest_{o}']);rows[str(o)]={'metrics':m.tolist(),'gain_pct':(100*(1-m/mb)).tolist()}
        pp=np.concatenate([preds[f'{kind}_{o}'] for o in EVAL]);m=score(yy,pp);rows['pooled']={'metrics':m.tolist(),'gain_pct':(100*(1-m/baseline)).tolist()};results['candidates'][kind]=rows;print(kind,rows['pooled'],flush=True)
    np.savez_compressed(P/f'{stem}_predictions.npz',**preds);(P/f'{stem}_results.json').write_text(json.dumps(results,indent=2));print('DONE',flush=True)

if __name__=='__main__':main()
