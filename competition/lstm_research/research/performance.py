"""Measure the data backend using exactly the same small LSTM and FP32 objective."""
from dataclasses import replace
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .common import BUDGET,Budget,write_json,seed_all,sync
from .data import Bank
from .model import Config

def profile(data,out):
    from lstm_lab.model import Config as OldConfig,Windows,ForecastNet,objective
    from lstm_lab.engine import to_device
    with Budget(BUDGET,'verify'):
        seed_all(42); cfg=OldConfig(model='basic',lookback=288,hidden=64,layers=1)
        ds=Windows(data.values,data.clock,864,cfg)
        batches=DataLoader(ds,batch_size=256,shuffle=False,drop_last=True,pin_memory=True,num_workers=0)
        iterator=iter(batches)
        bank=Bank(data,864,Config(hidden=64,spatial=False),'cuda')
        model=ForecastNet(cfg).cuda()
        first=to_device(next(iter(batches)),'cuda')
        def native(index):
            b=bank.batch(index); b['x']=b['x'][:,:,None]
            return b
        second=native(torch.arange(256,device='cuda'))
        for key in ['x','base','mean','std','y','ylog']:
            torch.testing.assert_close(first[key],second[key],rtol=1e-6,atol=1e-6)
        counts={'cpu':0,'gpu':0}
        def step(which):
            nonlocal iterator
            if which=='cpu':
                try: b=to_device(next(iterator),'cuda')
                except StopIteration:
                    iterator=iter(batches); b=to_device(next(iterator),'cuda')
            else:
                start=(counts['gpu']%(bank.size//256))*256
                b=native(torch.arange(start,start+256,device='cuda'))
            counts[which]+=1
            model.zero_grad(set_to_none=True); value=objective(model(b),b,cfg,{})
            value.backward()
        records={}
        for kind in ['cpu','gpu']:
            for _ in range(3): step(kind)
            times=[]
            for _ in range(20):
                sync('cuda'); start=time.perf_counter(); step(kind); sync('cuda'); times.append(time.perf_counter()-start)
            records[kind]={'median_step_seconds':float(np.median(times)),'p95_step_seconds':float(np.percentile(times,95)),
                           'examples_per_second':256/float(np.median(times)),'times':times}
        records['speedup']=records['cpu']['median_step_seconds']/records['gpu']['median_step_seconds']
        records['scope']='Same original FP32 basic LSTM, batch=256, forward+backward+data preparation; excludes optimizer update/checkpoint I/O.'
        write_json(out,records)
        print('DATA_BACKEND_SPEEDUP',records['speedup'],flush=True)

def smoke(data,out):
    from .train import train,predict
    cfg=Config(name='gpu_smoke',hidden=64,layers=1)
    with Budget(BUDGET,'verify') as budget:
        for precision in ['fp32','bf16']:
            c=replace(cfg,precision=precision,name='gpu_smoke_'+precision)
            train(data,c,720,out/precision,'cuda',2,budget,max_batches=2)
            a=predict(data,out/precision/'best.pt'); b=predict(data,out/precision/'best.pt')
            np.testing.assert_array_equal(a,b)
