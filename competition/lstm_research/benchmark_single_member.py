"""Cost of the predeclared seed-42 member; never changes the selected ensemble."""
from pathlib import Path
import time
import numpy as np
import torch
from research.common import ROOT,Data,Budget,BUDGET,read_json,write_json,sync,seed_all
from research.model import Config
from research.data import Bank
from research.train import load,infer

def main():
    out=ROOT/'runs/main'; data=Data()
    member=read_json(out/'candidate_manifest.json')['members'][0]
    assert member['backend']=='v2'
    path=out/'reports/single_member_benchmark.json'
    if path.exists(): raise FileExistsError(path)
    with Budget(BUDGET,'final'):
        seed_all(42); sync('cuda'); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        model,saved=load(member['path'],data,'cuda'); cfg=Config(**saved['config'])
        assert cfg.seed==42
        def run():
            bank=Bank(data,1728,cfg,'cuda',saved['scaler'],True)
            return infer(model,bank)
        actual=run(); sync('cuda'); cold=time.perf_counter()-start
        np.testing.assert_allclose(actual,np.load(out/'final_models/1728/0/prediction.npy'),rtol=1e-5,atol=1.)
        for _ in range(3): run()
        elapsed=[]
        for _ in range(20):
            sync('cuda'); start=time.perf_counter(); run(); sync('cuda'); elapsed.append(time.perf_counter()-start)
        write_json(path,{'seed':42,'selected_by_audit':False,'cold_model_load_features_first_forecast_seconds':cold,
            'cold_excludes_python_startup':True,'median_seconds':float(np.median(elapsed)),
            'p95_seconds':float(np.percentile(elapsed,95)),'warm_seconds':elapsed,
            'parameters':sum(p.numel() for p in model.parameters()),'weight_bytes':Path(member['path']).stat().st_size,
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'scope':'full 217x289 forecast including feature construction; fixed seed-42 member'})
    print('FIXED_SINGLE_MEMBER_BENCHMARK_COMPLETE',flush=True)

if __name__=='__main__': main()
