"""Forecast from physically truncated prefix files, using pinned installed models."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
H=289


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False))


def main(args):
    torch.set_num_threads(4);torch.manual_seed(42)
    plan=json.loads((ROOT/'plan.json').read_text())
    if args.model=='timestral':
        from timestral import TimestralForecaster
        model=TimestralForecaster.from_pretrained(args.weights,device='cuda',local_files_only=True)
    elif args.model=='t0gamma':
        from t0 import T0Forecaster
        model=T0Forecaster.from_pretrained(args.weights,local_files_only=True,token=False).cuda().eval()
    elif args.model=='timesfm':
        from timesfm3 import ModelConfig,TimesFM3Evaluator
        model=TimesFM3Evaluator(ModelConfig(checkpoint_path=args.weights,per_core_batch_size=4,device='cuda'))
    else:
        from chronos import Chronos2Pipeline
        model=Chronos2Pipeline.from_pretrained(args.weights,local_files_only=True,device_map='cuda')
    for item in plan['origins']:
        o=item['origin'];path=ROOT/f'prefix_{o}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        table=pd.read_csv(path);assert table.shape==(o,31)
        dates=pd.date_range(pd.to_datetime(table.iloc[0,0]),periods=o+H,freq='5min')
        phase=np.asarray(dates.hour*60+dates.minute)*2*np.pi/1440
        clock=np.stack([np.sin(phase),np.cos(phase)]).astype('float32')
        for transform in ('raw','log'):
            folder=ROOT/f'foundation/{args.model}/{transform}/{o}'
            if (folder/'complete.json').exists():continue
            x=table.iloc[:,1:].to_numpy(dtype='float32').T
            if transform=='log':x=np.log1p(x)
            tick=time.perf_counter()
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
                    levels=np.arange(1,10)/10;frames=[];future=[]
                    for c in range(30):
                        frames.append(pd.DataFrame(dict(id=str(c),timestamp=dates[:o],target=x[c],sin_tod=clock[0,:o],cos_tod=clock[1,:o])))
                        future.append(pd.DataFrame(dict(id=str(c),timestamp=dates[o:],sin_tod=clock[0,o:],cos_tod=clock[1,o:])))
                    result=model.predict_df(pd.concat(frames),future_df=pd.concat(future),prediction_length=H,
                        quantile_levels=levels.tolist(),id_column='id',timestamp_column='timestamp',target='target',
                        context_length=2048,batch_size=96,cross_learning=False)
                    q=np.stack([result.pivot(index='timestamp',columns='id',values=str(level) if str(level) in result else level)
                        .reindex(index=dates[o:],columns=[str(c) for c in range(30)]).to_numpy() for level in levels])
            q=np.asarray(q,float)
            if transform=='log':q=np.expm1(q)
            q=np.sort(np.maximum(q,0),axis=0)
            assert q.shape==(len(levels),H,30) and np.isfinite(q).all()
            folder.mkdir(parents=True,exist_ok=True);np.save(folder/'quantiles.npy',q)
            write(folder/'complete.json',dict(model=args.model,transform=transform,origin=o,levels=levels.tolist(),
                seconds=time.perf_counter()-tick,input_sha256=item['sha256'],max_observation=o-1,known_future_covariates='clock only'))
            print('COMPLETE',args.model,transform,o,flush=True)
    write(ROOT/f'foundation/{args.model}/complete.json',dict(origins=[i['origin'] for i in plan['origins']],weights=args.weights))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--weights',required=True);main(p.parse_args())
