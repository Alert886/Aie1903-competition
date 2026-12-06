"""Separate foundation inference; scratch.py never imports this module."""
import argparse,gc,time
import numpy as np
import pandas as pd
import torch
from common import *

OUT=RUN/'external'
MODEL_ROOT=Path(os.environ.get('AIE_MODELS',str(ROOT.parent/'portal_cell30_20261031/models')))
write_json=write
ORIGINS=sorted(set([288,576,864,1152,*DEV,*CHECK,FINAL]))
REPOS=[('amazon/chronos-2','chronos-2','29ec3766d36d6f73f0696f85560a422f50e8498c'),
       ('google/timesfm-3.0-pytorch','timesfm-3','43046b85ec22d584a13f8098c2ed39c889e129c2')]

def download():
    from huggingface_hub import snapshot_download
    for repo,name,revision in REPOS:
        snapshot_download(repo,revision=revision,local_dir=MODEL_ROOT/name,
                          allow_patterns=['*.json','*.safetensors','*.bin','*.pt','LICENSE','README.md'])
    write_json(MODEL_ROOT/'sources.json',[dict(repo=r,name=n,revision=v) for r,n,v in REPOS])

def run():
    data=Data();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    timing={};torch.backends.cudnn.benchmark=False
    from chronos import Chronos2Pipeline
    start=time.perf_counter()
    model=Chronos2Pipeline.from_pretrained(str(MODEL_ROOT/'chronos-2'),device_map='cuda',local_files_only=True)
    timing['chronos_load']=time.perf_counter()-start
    for origin in ORIGINS:
        target=OUT/f'chronos_{origin}.npy'
        if target.exists():continue
        frames=[];futures=[];start=time.perf_counter()
        for c,name in enumerate(data.columns):
            frames.append(pd.DataFrame(dict(id=name,timestamp=data.timestamps[:origin],target=data.values[:origin,c],
                          sin_tod=data.clock[:origin,0],cos_tod=data.clock[:origin,1])))
            futures.append(pd.DataFrame(dict(id=name,timestamp=data.timestamps[origin:origin+289],
                           sin_tod=data.clock[origin:origin+289,0],cos_tod=data.clock[origin:origin+289,1])))
        pred=model.predict_df(pd.concat(frames),future_df=pd.concat(futures),prediction_length=289,
                quantile_levels=[.4,.5],id_column='id',timestamp_column='timestamp',target='target',
                context_length=2048,batch_size=96,cross_learning=False)
        qs=[]
        for q in ['0.4','0.5']:
            col=q if q in pred else float(q)
            wide=pred.pivot(index='timestamp',columns='id',values=col).reindex(index=data.timestamps[origin:origin+289],columns=data.columns)
            qs.append(np.maximum(wide.to_numpy(dtype='float64'),0))
        arr=np.mean(qs,axis=0);assert arr.shape==(289,CELLS) and np.isfinite(arr).all()
        np.save(target,arr);timing[f'chronos_{origin}']=time.perf_counter()-start;print('CHRONOS',origin,timing[f'chronos_{origin}'],flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    from timesfm3 import ModelConfig,TimesFM3Evaluator
    start=time.perf_counter()
    model=TimesFM3Evaluator(ModelConfig(checkpoint_path=str(MODEL_ROOT/'timesfm-3'),per_core_batch_size=4,device='cuda'))
    timing['timesfm_load']=time.perf_counter()-start
    for origin in ORIGINS:
        target=OUT/f'timesfm_{origin}.npy'
        if target.exists():continue
        start=time.perf_counter()
        forecast=list(model.predict_batch(contexts=[np.ascontiguousarray(data.values[:origin].T,dtype='float32')],horizon=289,
                     past_future_covariates=[data.clock[:origin+289].T.copy()],return_quantiles=True,
                     use_symmetric_averaging=False,make_positive=True,sort_quantiles=True,use_znorm=False,padding_mode='none'))
        q=np.asarray(forecast[0].quantiles);assert q.shape==(CELLS,289,9),q.shape
        arr=np.maximum((q[:,:,3]+q[:,:,4]).T/2,0).astype('float64');assert np.isfinite(arr).all()
        np.save(target,arr);timing[f'timesfm_{origin}']=time.perf_counter()-start;print('TIMESFM',origin,timing[f'timesfm_{origin}'],flush=True)
    write_json(OUT/'manifest.json',dict(data=data.fingerprint,repos=REPOS,timing=timing,
                 recipe='q40/q50 average, then equal-weight Chronos-2 and TimesFM-3'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['download','run']);a=p.parse_args()
    (download if a.mode=='download' else run)()
