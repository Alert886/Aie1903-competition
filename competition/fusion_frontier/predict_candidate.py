"""Inference from saved tree/LSTM weights and the verified foundation forecast."""
import argparse,importlib.util,time
from common import *
sys.path.insert(0,str(ROOT/'vendor'))
import lightgbm as lgb
import torch
from cpu_models import features
from finish import apply

def load(origin,device):
    frozen=read_json(ROOT/'runs/frozen.json')
    for n,h in frozen['source_hashes'].items():assert sha(ROOT/n)==h,n
    assert frozen['selection']['members'][1]=='previous_fixed300'
    spec=importlib.util.spec_from_file_location('frozen_robust_predict',ROBUST/'predict.py')
    module=importlib.util.module_from_spec(spec);sys.path.insert(0,str(ROBUST));spec.loader.exec_module(module)
    data=Data();_,entries=module.load_members(data,origin,device)
    tree=lgb.Booster(model_str=(ROOT/f'runs/final_models/{origin}/tree.txt').read_text(encoding='utf-8'))
    def run():
        lstm=module.run_members(data,entries,origin,device)
        x=features(data.values[:origin],origin);d=tree.predict(x.reshape(-1,x.shape[-1]),num_threads=4).reshape(289,217)
        tree_pred=np.maximum(np.expm1(np.log1p(raw(origin))+np.clip(d,-1,1)),0)
        return apply(enhanced(origin),tree_pred,lstm,frozen['selection']['coefficients'])
    return run,entries

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--out',type=Path);p.add_argument('--benchmark',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);data=Data();start=time.perf_counter();run,entries=load(1728,a.device);prediction=run()
    if a.device=='cuda':torch.cuda.synchronize()
    cold=time.perf_counter()-start
    expected=np.load(ROOT/'runs/final_models/1728/candidate.npy')
    np.testing.assert_allclose(prediction,expected,rtol=2e-4,atol=1.)
    result={'device':a.device,'cold_seconds':cold,'max_abs_reload_difference':float(np.abs(prediction-expected).max()),'reload_pass':True}
    if a.benchmark:
        for _ in range(3):run()
        times=[]
        for _ in range(20):
            if a.device=='cuda':torch.cuda.synchronize()
            begin=time.perf_counter();run()
            if a.device=='cuda':torch.cuda.synchronize()
            times.append(time.perf_counter()-begin)
        result.update(median_seconds=float(np.median(times)),p95_seconds=float(np.percentile(times,95)),samples_seconds=times,
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None,
            scope='217 x 289: history features, saved tree, three saved LSTMs, load gating; foundation inference is separately required and excluded')
    write_json(ROOT/f'runs/reload_{a.device}.json',result)
    if a.out:
        assert not a.out.exists(),'Never overwrite an existing candidate'
        import pandas as pd
        frame=pd.DataFrame(prediction,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:]);frame.to_csv(a.out,index=False)
    print(result,flush=True)
if __name__=='__main__':main()
