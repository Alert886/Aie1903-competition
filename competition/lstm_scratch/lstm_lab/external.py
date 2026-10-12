"""Comparison-only foundation models. No predictions are exposed to LSTM training."""
from pathlib import Path
import gc
import importlib.metadata
import time
import numpy as np
import pandas as pd
import torch
from .core import DEV,AUDIT,FINAL,HORIZON,sha,write_json,read_json,environment,Budget

ORIGINS=sorted(set([288,576,864,1152,*DEV,AUDIT,FINAL]))

def calibration(values,raw,origin):
    # Reproduce the frozen earlier implementation: clock median across cells,
    # 0.5 shrink, deduplicated historical out-of-sample targets only.
    by_timestamp={}
    for past in [288,576,864,1152]:
        if past>=origin: continue
        for h in range(HORIZON):
            t=past+h
            if t<origin:
                by_timestamp[t]=np.log(np.maximum(values[t],1))-np.log(np.maximum(raw[past][h],1))
    adjustment=np.zeros(288)
    for slot in range(288):
        chunks=[v for t,v in by_timestamp.items() if t%288==slot]
        if chunks: adjustment[slot]=0.5*np.median(np.concatenate(chunks))
    factor=np.exp(adjustment[np.arange(origin,origin+HORIZON)%288])[:,None]
    return raw[origin]*factor

def weight_manifest(path):
    files=sorted(p for p in Path(path).rglob('*') if p.is_file() and p.suffix in ('.safetensors','.bin','.pt','.json'))
    if not any(p.suffix in ('.safetensors','.bin','.pt') for p in files): raise ValueError('No model weights at '+str(path))
    return {str(p.relative_to(path)):sha(p) for p in files}

def build_reference(data,out,chronos_path,timesfm_path,device,budget_path):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise FileExistsError('External reference is immutable')
    weights={'chronos':weight_manifest(chronos_path),'timesfm':weight_manifest(timesfm_path)}
    provenance={'data':data.fingerprint,'weights':weights,'environment':environment(),
                'packages':{p:importlib.metadata.version(p) for p in ['chronos-forecasting','timesfm']}}
    if (out/'provenance.json').exists() and read_json(out/'provenance.json')!=provenance:
        raise ValueError('Reference environment/weights changed during resume')
    write_json(out/'provenance.json',provenance)
    timing={}
    with Budget(budget_path,'baseline') as budget:
        from chronos import Chronos2Pipeline
        t=time.perf_counter(); pipeline=Chronos2Pipeline.from_pretrained(str(chronos_path),device_map=device,local_files_only=True)
        timing['chronos_load_seconds']=time.perf_counter()-t
        for origin in ORIGINS:
            budget.check(); target=out/f'chronos_{origin}.npy'
            if target.exists(): continue
            matrices=[]; t=time.perf_counter()
            for start in range(0,217,32):
                cols=data.columns[start:start+32]; frames=[]; futures=[]
                for c,name in enumerate(cols,start):
                    frames.append(pd.DataFrame({'id':name,'timestamp':data.timestamps[:origin],
                                  'target':data.values[:origin,c],'sin_tod':data.clock[:origin,0],'cos_tod':data.clock[:origin,1]}))
                    futures.append(pd.DataFrame({'id':name,'timestamp':data.timestamps[origin:origin+HORIZON],
                                   'sin_tod':data.clock[origin:origin+HORIZON,0],'cos_tod':data.clock[origin:origin+HORIZON,1]}))
                pred=pipeline.predict_df(pd.concat(frames),future_df=pd.concat(futures),prediction_length=HORIZON,
                     quantile_levels=[.4,.5],id_column='id',timestamp_column='timestamp',target='target',
                     context_length=2048,batch_size=96,cross_learning=False)
                qs=[]
                for q in ['0.4','0.5']:
                    col=q if q in pred else float(q)
                    wide=pred.pivot(index='timestamp',columns='id',values=col).reindex(index=data.timestamps[origin:origin+HORIZON],columns=cols)
                    qs.append(np.maximum(wide.to_numpy(dtype='float64'),0))
                matrices.append(np.mean(qs,axis=0))
            arr=np.concatenate(matrices,axis=1)
            if arr.shape!=(289,217) or not np.isfinite(arr).all(): raise ValueError('Invalid Chronos output')
            np.save(target,arr); timing[f'chronos_{origin}']=time.perf_counter()-t
            print('CHRONOS',origin,flush=True)
        del pipeline; gc.collect(); torch.cuda.empty_cache()
        from timesfm3 import ModelConfig,TimesFM3Evaluator
        t=time.perf_counter(); model=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(timesfm_path),per_core_batch_size=4,device=device))
        timing['timesfm_load_seconds']=time.perf_counter()-t
        for origin in ORIGINS:
            budget.check(); target=out/f'timesfm_{origin}.npy'
            if target.exists(): continue
            t=time.perf_counter()
            forecasts=list(model.predict_batch(contexts=[np.ascontiguousarray(data.values[:origin].T,dtype='float32')],
                            horizon=HORIZON,past_future_covariates=[data.clock[:origin+HORIZON].T.copy()],
                            return_quantiles=True,use_symmetric_averaging=False,make_positive=True,sort_quantiles=True,
                            use_znorm=False,padding_mode='none'))
            q=np.asarray(forecasts[0].quantiles)
            if q.shape!=(217,289,9): raise ValueError('Unexpected TimesFM shape')
            arr=np.maximum((q[:,:,3]+q[:,:,4]).T/2,0).astype('float64')
            if not np.isfinite(arr).all(): raise ValueError('Invalid TimesFM output')
            np.save(target,arr); timing[f'timesfm_{origin}']=time.perf_counter()-t
            print('TIMESFM',origin,flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
        raw={o:.5*(np.load(out/f'chronos_{o}.npy')+np.load(out/f'timesfm_{o}.npy')) for o in ORIGINS}
        for origin in ORIGINS: np.save(out/f'fusion_{origin}.npy',calibration(data.values,raw,origin))
        from .external_cost import benchmark_pair
        benchmark_pair(data,out,chronos_path,timesfm_path,device,budget)
    write_json(out/'manifest.json',{'data':data.fingerprint,'horizon':289,'files':{p.name:sha(p) for p in out.glob('*.npy')},
               'provenance':provenance,'timing':timing,'pretraining_cost':'unknown',
               'recipe':'equal q40/q50; equal Chronos/TimesFM; clock log-median correction x0.5, historical labels only',
               'identity':'recreated aligned reference; not assumed byte-identical to old calendar-day candidate'})
