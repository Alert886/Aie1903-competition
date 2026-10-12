"""Load the frozen three-seed scratch LSTM and apply its bounded fusion."""
from pathlib import Path
import argparse,time
import numpy as np
import pandas as pd
import torch
from research.common import ROOT,Data,read_json,write_json,sha,seed_all,sync
from research.model import Config,Forecaster
from research.data import Bank
from research.train import infer
from step_experiment import OUT,source_hash,snapshot,CappedBudget
from blend_ops import transform

def load_members(data,origin,device):
    frozen=read_json(OUT/'frozen.json');assert frozen['source_sha256']==source_hash()
    selected=frozen['selected'];assert selected['source']=='steps'
    entries=[]
    for seed in selected['seeds']:
        cfg=Config(**{**selected['config'],'seed':seed});seed_all(seed)
        path=snapshot(cfg,origin,selected['steps']);saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['code_sha256']==source_hash() and saved['identity']['data']==data.fingerprint
        model=Forecaster(cfg).to(device);model.load_state_dict(saved['state_dict']);model.eval()
        entries.append((model,saved,path))
    return selected,entries

def run_members(data,entries,origin,device):
    predictions=[]
    for model,saved,_ in entries:
        bank=Bank(data,origin,model.cfg,device,saved['scaler'],True)
        predictions.append(infer(model,bank))
    return np.mean(predictions,axis=0)

def benchmark():
    data=Data();torch.set_num_threads(4)
    with CappedBudget('final'):
        torch.cuda.reset_peak_memory_stats();sync('cuda');start=time.perf_counter()
        selected,entries=load_members(data,1728,'cuda')
        baseline=np.load(ROOT/'runs/enhanced/1728.npy')
        def run():return transform(baseline,run_members(data,entries,1728,'cuda'),selected['mode'],selected['weight'])
        actual=run();sync('cuda');cold=time.perf_counter()-start
        np.testing.assert_array_equal(actual,np.load(ROOT/'runs/final/enhanced_frozen_hybrid_1728.npy'))
        for _ in range(3):run()
        samples=[]
        for _ in range(20):
            sync('cuda');start=time.perf_counter();run();sync('cuda');samples.append(time.perf_counter()-start)
        result={'median_seconds':float(np.median(samples)),'p95_seconds':float(np.percentile(samples,95)),
            'cold_model_features_first_seconds':cold,'samples_seconds':samples,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'parameters':sum(p.numel() for model,_,_ in entries for p in model.parameters()),
            'weight_bytes':sum(p.stat().st_size for _,_,p in entries),'gpu_reload_exact':True,
            'scope':'Full 217x289 scratch-LSTM features, three-member inference and bounded blending; foundation inference excluded and required separately.'}
        write_json(ROOT/'runs/final/benchmark.json',result);print(result,flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--foundation',type=Path);parser.add_argument('--out',type=Path);args=parser.parse_args()
    if args.benchmark:return benchmark()
    if args.foundation is None or args.out is None:parser.error('--foundation and --out required')
    if args.out.exists():raise FileExistsError(args.out)
    data=Data();f=pd.read_csv(args.foundation)
    assert f.columns.tolist()==['timestamp',*data.columns] and f.shape==(289,218)
    assert pd.DatetimeIndex(pd.to_datetime(f.timestamp)).as_unit('ns').equals(data.timestamps[1728:2017].as_unit('ns'))
    baseline=f[data.columns].to_numpy();assert np.isfinite(baseline).all() and (baseline>=0).all()
    torch.set_num_threads(4);selected,entries=load_members(data,1728,args.device)
    lstm=run_members(data,entries,1728,args.device);f[data.columns]=transform(baseline,lstm,selected['mode'],selected['weight'])
    args.out.parent.mkdir(parents=True,exist_ok=True);f.to_csv(args.out,index=False)
    print('CANDIDATE_SAVED_NO_SUBMISSION',args.out)

if __name__=='__main__':main()
