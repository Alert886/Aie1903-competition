"""Weekday-only foundation forecasts, fixed archived configurations."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ORIGINS=[576,865,1440]
H=289

def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False))

def main(args):
    torch.set_num_threads(4);torch.manual_seed(42)
    table=pd.read_csv(args.data);y=table.iloc[:,1:].to_numpy(dtype=float);assert y.shape==(1440,30)
    stamps=pd.to_datetime(table.iloc[:,0]);assert (stamps.dt.dayofweek<5).all()
    if args.model=='timestral':
        from timestral import TimestralForecaster
        model=TimestralForecaster.from_pretrained(str(args.weights),device='cuda',local_files_only=True)
    elif args.model=='t0gamma':
        from t0 import T0Forecaster
        model=T0Forecaster.from_pretrained(str(args.weights),local_files_only=True,token=False).cuda().eval()
    elif args.model=='timesfm':
        from timesfm3 import ModelConfig,TimesFM3Evaluator
        model=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(args.weights),per_core_batch_size=4,device='cuda'))
    else:
        from chronos import Chronos2Pipeline
        model=Chronos2Pipeline.from_pretrained(str(args.weights),local_files_only=True,device_map='cuda')
    for transform in ['raw','log']:
        for o in ORIGINS:
            folder=args.out/args.model/transform/str(o);folder.mkdir(parents=True,exist_ok=True)
            x=y[:o].astype('float32').T
            if transform=='log':x=np.log1p(x)
            phase=np.arange(o+H)*2*np.pi/288
            clock=np.stack([np.sin(phase),np.cos(phase)]).astype('float32')
            start=time.perf_counter()
            with torch.inference_mode():
                if args.model=='timestral':
                    result=model.forecast(x[None],prediction_length=H,known_covariates=clock[None])
                    q=result.quantiles.detach().float().cpu().numpy().reshape(30,H,-1).transpose(2,1,0)
                    levels=np.array(result.quantile_levels)
                elif args.model=='t0gamma':
                    levels=np.array([.01,*[i/20 for i in range(1,20)],.99])
                    result=model.predict(torch.tensor(x[None],device='cuda'),horizon=H,quantile_levels=levels.tolist(),
                        future_covariates=torch.tensor(clock[None],device='cuda'),trim_leading_missing=True,
                        symmetric_averaging=True,clip_nonnegative=True,snap_integers=False)
                    q=result.quantiles.detach().float().cpu().numpy().reshape(30,H,-1).transpose(2,1,0)
                elif args.model=='timesfm':
                    levels=np.arange(1,10)/10
                    result=list(model.predict_batch(contexts=[x],horizon=H,past_future_covariates=[clock],return_quantiles=True,
                        use_symmetric_averaging=False,make_positive=True,sort_quantiles=True,use_znorm=False,padding_mode='none'))[0]
                    q=np.asarray(result.quantiles).transpose(2,1,0)
                else:
                    levels=np.arange(1,10)/10
                    dates=pd.date_range(stamps.iloc[0],periods=o+H,freq='5min')
                    frames=[];future=[]
                    for c in range(30):
                        frames.append(pd.DataFrame(dict(id=str(c),timestamp=dates[:o],target=x[c],sin_tod=clock[0,:o],cos_tod=clock[1,:o])))
                        future.append(pd.DataFrame(dict(id=str(c),timestamp=dates[o:],sin_tod=clock[0,o:],cos_tod=clock[1,o:])))
                    result=model.predict_df(pd.concat(frames),future_df=pd.concat(future),prediction_length=H,
                        quantile_levels=levels.tolist(),id_column='id',timestamp_column='timestamp',target='target',
                        context_length=2048,batch_size=96,cross_learning=False)
                    q=np.stack([result.pivot(index='timestamp',columns='id',values=str(level) if str(level) in result else level)
                        .reindex(index=dates[o:],columns=[str(c) for c in range(30)]).to_numpy() for level in levels])
            q=np.asarray(q,dtype=float)
            if transform=='log':q=np.expm1(q)
            q=np.sort(np.maximum(q,0),axis=0);assert q.shape==(len(levels),H,30) and np.isfinite(q).all()
            np.save(folder/'quantiles.npy',q)
            write(folder/'complete.json',dict(model=args.model,transform=transform,origin=o,levels=levels.tolist(),
                seconds=time.perf_counter()-start,weekday_inputs_only=True,imputed_context_rows=2 if o==1440 else 0))
            print('COMPLETE',args.model,transform,o,round(time.perf_counter()-start,2),flush=True)
    write(args.out/args.model/'complete.json',dict(origins=ORIGINS,transforms=['raw','log'],sunday_labels_received=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['chronos','timesfm','timestral','t0gamma'],required=True)
    for n in ['data','weights','out']:p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
