"""Two new pinned zero-shot experts; full-prefix inference and native quantile preservation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,json,time,hashlib,sys
import numpy as np
import pandas as pd
import torch

ALL=[576,720,864,1008,1152,1439,1728]
RECIPES=['raw_joint_clock','log_joint_clock','raw_uni_clock']
LEVELS=[.01,*[i/20 for i in range(1,20)],.99]

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def inputs(values,o,recipe):
    v=np.ascontiguousarray(values[:o],dtype=np.float32)
    if recipe.startswith('log'):v=np.log1p(v)
    x=v.T[None] if 'joint' in recipe else v.T[:,None,:]
    phase=(np.arange(o+289)-2)*2*np.pi/288
    clock=np.stack([np.sin(phase),np.cos(phase)]).astype('float32')
    return x.copy(),np.broadcast_to(clock,(len(x),2,o+289)).copy()

def main(args):
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    y=pd.read_csv(args.data).iloc[:,1:].to_numpy(dtype=float);assert y.shape==(1728,30)
    if args.model=='timestral':
        from timestral import TimestralForecaster
        model=TimestralForecaster.from_pretrained(str(args.weights),device='cuda',local_files_only=True)
    else:
        from t0 import T0Forecaster
        model=T0Forecaster.from_pretrained(str(args.weights),local_files_only=True,token=False).cuda().eval()
    for recipe in RECIPES:
        for o in ALL:
            folder=args.out/args.model/recipe/str(o);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'complete.json').exists():continue
            x,clock=inputs(y,o,recipe);changed=y.copy();changed[o:]=1e12
            xx,cc=inputs(changed,o,recipe);np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(clock,cc)
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            with torch.inference_mode():
                if args.model=='timestral':
                    result=model.forecast(x,prediction_length=289,known_covariates=clock)
                    raw=result.quantiles
                    if hasattr(raw,'detach'):raw=raw.detach().float().cpu().numpy()
                    levels=np.asarray(result.quantile_levels)
                else:
                    result=model.predict(torch.tensor(x,device='cuda'),horizon=289,quantile_levels=LEVELS,
                        future_covariates=torch.tensor(clock,device='cuda'),trim_leading_missing=True,
                        symmetric_averaging=True,clip_nonnegative=True,snap_integers=False)
                    raw=result.quantiles.detach().float().cpu().numpy();levels=np.array(LEVELS)
            # Native outputs can flatten batch and variates; preserve the order given to the model.
            raw=np.asarray(raw).reshape(30,289,len(levels)).transpose(2,1,0).astype('float64')
            if recipe.startswith('log'):
                with np.errstate(over='raise',invalid='raise'):raw=np.expm1(raw)
            assert np.isfinite(raw).all() and raw.shape==(len(levels),289,30)
            crossings=int((np.diff(raw,axis=0)<0).sum());q=np.sort(np.maximum(raw,0),axis=0)
            np.save(folder/'quantiles.npy',q)
            torch.cuda.synchronize()
            write(folder/'complete.json',dict(model=args.model,recipe=recipe,origin=o,levels=levels.tolist(),
                seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                crossings_before_sort=crossings,prefix_invariance=True,context=o,seed=42,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
            print('EXPERT_COMPLETE',args.model,recipe,o,round(time.perf_counter()-start,2),flush=True)
    write(args.out/args.model/'complete.json',dict(model=args.model,recipes=RECIPES,origins=ALL,torch=torch.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),parameters='see pinned model config'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['timestral','t0gamma'],required=True)
    for name in ['data','weights','out']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
