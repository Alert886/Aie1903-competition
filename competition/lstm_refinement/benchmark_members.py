import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc,time
from pathlib import Path
import numpy as np
import torch
from research.common import ROOT,BUDGET,Budget,Data,read_json,write_json,FINAL,sync,seed_all
from research.model import Config
from research.data import Bank
from research.train import load,infer
data=Data(); out=ROOT/'runs/main'
paths=read_json(out/'candidate_manifest.json')['members']
seed_all(42); torch.zeros(1,device='cuda'); sync('cuda')
def measure(count):
    torch.cuda.reset_peak_memory_stats(); sync('cuda'); start=time.perf_counter()
    entries=[load(path,data,'cuda') for path in paths[:count]]
    def run():
        values=[]
        for model,saved in entries:
            bank=Bank(data,FINAL,Config(**saved['config']),'cuda',saved['scaler'],True)
            values.append(infer(model,bank))
        return np.mean(values,axis=0)
    actual=run(); sync('cuda'); cold=time.perf_counter()-start
    expected=np.mean([np.load(out/'final_models'/str(FINAL)/str(i)/'prediction.npy') for i in range(count)],axis=0)
    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1)
    for _ in range(3): run()
    times=[]
    for _ in range(20):
        sync('cuda'); start=time.perf_counter(); run(); sync('cuda'); times.append(time.perf_counter()-start)
    return {'members':count,'median_seconds':float(np.median(times)),'p95_seconds':float(np.percentile(times,95)),
            'cold_model_features_first_seconds':cold,'warm_samples':times,
            'parameters':sum(sum(p.numel() for p in model.parameters()) for model,_ in entries),
            'weight_bytes':sum(Path(p).stat().st_size for p in paths[:count]),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'scope':'Full 217x289 including features and averaging. CUDA context and Python startup excluded.'}
records=[]
with Budget(BUDGET,'final'):
    for count in [1,3]:
        records.append(measure(count)); gc.collect(); torch.cuda.empty_cache()
write_json(out/'member_benchmarks.json',records)
print('MEMBER_BENCHMARKS',[(r['members'],r['median_seconds']) for r in records])
