"""Supplementary solo-model cold/memory measurements after the main GPU job ends."""
from pathlib import Path
import os
import sys
import gc
import time
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from lstm_lab.core import Data, Budget, write_json

def main():
    data=Data(ROOT/'data'); out=ROOT/'runs/main'
    candidate=Path(os.environ.get('AIE1903_FINAL_CANDIDATE',str(out/'candidate_manifest.json')))
    assert candidate.exists(), 'Run after the main experiment.'
    if (out/'reports/solo_benchmark.json').exists():
        raise FileExistsError('Already measured')
    from chronos import Chronos2Pipeline
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    records={}
    with Budget(out/'budget.json','baseline') as budget:
        for name in ['chronos','timesfm']:
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            path=ROOT/'models'/('chronos-2' if name=='chronos' else 'timesfm-3')
            if name=='chronos':
                model=Chronos2Pipeline.from_pretrained(str(path),device_map='cuda',local_files_only=True)
                def forecast():
                    chunks=[]
                    for j in range(0,217,32):
                        cols=data.columns[j:j+32]; frames=[]; future=[]
                        for c,label in enumerate(cols,j):
                            frames.append(pd.DataFrame(dict(id=label,timestamp=data.timestamps[:1728],target=data.values[:,c],sin_tod=data.clock[:1728,0],cos_tod=data.clock[:1728,1])))
                            future.append(pd.DataFrame(dict(id=label,timestamp=data.timestamps[1728:],sin_tod=data.clock[1728:,0],cos_tod=data.clock[1728:,1])))
                        pred=model.predict_df(pd.concat(frames),future_df=pd.concat(future),prediction_length=289,quantile_levels=[.4,.5],id_column='id',timestamp_column='timestamp',target='target',context_length=2048,batch_size=96,cross_learning=False)
                        q=[]
                        for quantile in ['0.4','0.5']:
                            column=quantile if quantile in pred else float(quantile)
                            q.append(np.maximum(pred.pivot(index='timestamp',columns='id',values=column).reindex(index=data.timestamps[1728:],columns=cols).to_numpy(),0))
                        chunks.append(np.mean(q,axis=0))
                    return np.concatenate(chunks,axis=1)
            else:
                model=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(path),per_core_batch_size=4,device='cuda'))
                def forecast():
                    q=np.asarray(list(model.predict_batch(contexts=[np.ascontiguousarray(data.values.T,dtype='float32')],horizon=289,past_future_covariates=[data.clock.T.copy()],return_quantiles=True,use_symmetric_averaging=False,make_positive=True,sort_quantiles=True,use_znorm=False,padding_mode='none'))[0].quantiles)
                    return np.maximum((q[:,:,3]+q[:,:,4]).T/2,0)
            actual=forecast(); torch.cuda.synchronize(); cold=time.perf_counter()-start
            np.testing.assert_allclose(actual,np.load(out/f'reference/{name}_1728.npy'),rtol=1e-5,atol=1.)
            for _ in range(3): forecast()
            elapsed=[]
            for _ in range(20):
                budget.check(); torch.cuda.synchronize(); start=time.perf_counter(); forecast(); torch.cuda.synchronize()
                elapsed.append(time.perf_counter()-start)
            records[name]={
                'cold_model_load_features_first_forecast_seconds':cold,
                'median_seconds':float(np.median(elapsed)), 'p95_seconds':float(np.percentile(elapsed,95)),
                'warm_seconds':elapsed, 'parameters':sum(p.numel() for p in model.model.parameters()),
                'weight_bytes':sum(p.stat().st_size for p in path.rglob('*') if p.suffix in ['.safetensors','.bin','.pt']),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                'cold_excludes_python_startup':True, 'pretraining_cost':'unknown',
                'scope':'one model resident; full 217x289 task including feature/input/output construction',
            }
            del forecast,model,actual; gc.collect(); torch.cuda.empty_cache()
    write_json(out/'reports/solo_benchmark.json',records)
    print({k:{a:b for a,b in v.items() if a!='warm_seconds'} for k,v in records.items()},flush=True)

if __name__=='__main__': main()
