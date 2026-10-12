"""Full foundation-model comparison timing; cold excludes interpreter startup."""
import gc
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .core import FINAL,HORIZON,write_json
from .engine import sync
from .external import calibration

def benchmark_pair(data,out,chronos_path,timesfm_path,device,budget):
    from chronos import Chronos2Pipeline
    from timesfm3 import ModelConfig,TimesFM3Evaluator
    sync(device); start=time.perf_counter()
    if str(device).startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    chronos=Chronos2Pipeline.from_pretrained(str(chronos_path),device_map=device,local_files_only=True)
    timesfm=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(timesfm_path),per_core_batch_size=4,device=device))
    o=FINAL; ts=data.timestamps; clock=data.clock
    raw={i:.5*(np.load(Path(out)/f'chronos_{i}.npy')+np.load(Path(out)/f'timesfm_{i}.npy')) for i in [288,576,864,1152]}
    def predict_chronos():
        result=[]
        for j in range(0,217,32):
            cols=data.columns[j:j+32]; frames=[]; future=[]
            for c,name in enumerate(cols,j):
                frames.append(pd.DataFrame(dict(id=name,timestamp=ts[:o],target=data.values[:o,c],sin_tod=clock[:o,0],cos_tod=clock[:o,1])))
                future.append(pd.DataFrame(dict(id=name,timestamp=ts[o:o+289],sin_tod=clock[o:o+289,0],cos_tod=clock[o:o+289,1])))
            p=chronos.predict_df(pd.concat(frames),future_df=pd.concat(future),prediction_length=289,quantile_levels=[.4,.5],
                 id_column='id',timestamp_column='timestamp',target='target',context_length=2048,batch_size=96,cross_learning=False)
            q=[]
            for name in ['0.4','0.5']:
                name=name if name in p else float(name)
                q.append(np.maximum(p.pivot(index='timestamp',columns='id',values=name).reindex(index=ts[o:o+289],columns=cols).to_numpy(),0))
            result.append(np.mean(q,axis=0))
        return np.concatenate(result,axis=1)
    def predict_timesfm():
        q=np.asarray(list(timesfm.predict_batch(contexts=[np.ascontiguousarray(data.values.T,dtype='float32')],horizon=289,
                         past_future_covariates=[clock[:o+289].T.copy()],return_quantiles=True,use_symmetric_averaging=False,
                         make_positive=True,sort_quantiles=True,use_znorm=False,padding_mode='none'))[0].quantiles)
        return np.maximum((q[:,:,3]+q[:,:,4]).T/2,0)
    def fused():
        current=dict(raw); current[o]=.5*(predict_chronos()+predict_timesfm())
        return calibration(data.values,current,o)
    expected=np.load(Path(out)/f'fusion_{o}.npy')
    actual=fused(); sync(device); cold=time.perf_counter()-start
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1.)
    # Individual timings are explicitly for the resident pair, not their solo memory footprints.
    records={}
    for name,fn in [('chronos',predict_chronos),('timesfm',predict_timesfm),('fusion',fused)]:
        for _ in range(3): fn()
        elapsed=[]
        for _ in range(20):
            budget.check(); sync(device); t=time.perf_counter(); fn(); sync(device); elapsed.append(time.perf_counter()-t)
        records[name]={'warm_seconds':elapsed,'median_seconds':float(np.median(elapsed)),'p95_seconds':float(np.percentile(elapsed,95))}
    records['fusion'].update(cold_model_load_features_first_forecast_seconds=cold,cold_excludes_python_startup=True,
                parameters=sum(p.numel() for p in chronos.model.parameters())+sum(p.numel() for p in timesfm.model.parameters()),
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else None,
                weight_bytes=sum(p.stat().st_size for root in [chronos_path,timesfm_path] for p in Path(root).rglob('*') if p.suffix in ['.safetensors','.pt','.bin']),
                pretraining_cost='unknown',scope='full 217x289 prediction including input/output construction and frozen calibration; both models resident')
    write_json(Path(out)/'benchmark.json',records)
    del chronos,timesfm; gc.collect(); torch.cuda.empty_cache()
