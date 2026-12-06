"""Measure only fixed Sundial sampling + decoding + correction, with cached anchor."""
from pathlib import Path
import sys,time,hashlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;P=ROOT.parent
sys.path.insert(0,str(P/'foundation_sundial_20261018'))
import run_sundial as native
import numpy as np

def main():
    import torch
    future=native.read(ROOT/'future_registration.json')
    for path,digest in future['source_sha256'].items():assert native.c.sha(P/path)==digest,path
    confirmation=native.read(ROOT/'runs/confirmation.json');recipe=confirmation['candidates'][0]
    assert recipe['one_percent_met'] and recipe['qualifies_upgrade']
    assert recipe['name']==native.read(ROOT/'runs/frozen.json')['selected'][0]['name']
    p,_=native.guard(True);native.settings();data=native.c.Data();origin=1728
    cfg=dict(name='log1p_c576',context=576,transform='log1p');x=native.inputs(data.values,origin,cfg)
    anchorpath=P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6/1728.npy'
    pub=np.load(anchorpath,allow_pickle=False);expected=np.load(P/recipe['predictions']['1728']['path'],allow_pickle=False)
    assert native.c.sha(P/recipe['predictions']['1728']['path'])==recipe['predictions']['1728']['sha256']
    alpha,cal=recipe['recipe']['coefficients'];torch.cuda.synchronize();start=time.perf_counter();model=native.model_load('cuda');torch.cuda.synchronize();loadtime=time.perf_counter()-start
    def task():
        torch.cuda.synchronize();start=time.perf_counter();parts=[];peaks=[];sample_seconds=[]
        for seed in [42,1903,2026]:
            raw,stats=native.forward(model,x,seed,origin,p)
            parts.append(native.physical(raw,'log1p'));peaks.append(stats['peak_bytes']);sample_seconds.append(stats['inference_seconds'])
        pooled=np.concatenate(parts,axis=1);q=np.median(pooled,axis=1).T
        d=np.clip(pub/(pub+1e6)*(q-pub),-.5*pub,.5*pub)
        result=pub+np.stack([d,pub],axis=-1)@np.array([alpha,cal])
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        return result,dict(seconds=elapsed,peak_bytes=max(peaks),per_seed_inference_seconds=sample_seconds)
    result,cold=task();maxerr=float(abs(result-expected).max());maxrel=float(np.max(abs(result-expected)/np.maximum(abs(expected),1)))
    assert np.allclose(result,expected,rtol=1e-14,atol=0),(maxerr,maxrel)
    timings=[]
    for index in range(20):
        result,stats=task();assert np.allclose(result,expected,rtol=1e-14,atol=0);timings.append(stats);print('BENCH',index+1,stats['seconds'],flush=True)
    seconds=[r['seconds'] for r in timings]
    native.write(ROOT/'runs/increment_benchmark.json',dict(scope='Incremental Sundial only: 217x576 input, seeds42/1903/2026 each128draws, inverse transform, floor0, NumPy pooled384median and signed correction. Published anchor loaded from cache; excludes Chronos/TimesFM/LSTM/Toto original pipeline.',
        source_sha256=native.c.sha(Path(__file__)),confirmation_sha256=native.c.sha(ROOT/'runs/confirmation.json'),future_registration_sha256=native.c.sha(ROOT/'future_registration.json'),origin=1728,
        anchor_sha256=native.c.sha(anchorpath),expected_candidate_sha256=recipe['predictions']['1728']['sha256'],candidate=recipe['name'],coefficients=[alpha,cal],
        input_float32_sha256=hashlib.sha256(x.tobytes()).hexdigest(),gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,cuda=torch.version.cuda,
        parameter_count=sum(t.numel() for t in model.parameters()),weight_bytes=(P/'foundation_sundial_20261018/checkpoint/model.safetensors').stat().st_size,
        cold_model_load_seconds=loadtime,first_complete_task=cold,repeat_count=20,median_seconds=float(np.median(seconds)),p95_seconds=float(np.percentile(seconds,95)),peak_bytes=max(r['peak_bytes'] for r in timings),
        fixed_seeds=[42,1903,2026],samples_per_seed=128,batch_size=8,CUDA_synchronized=True,verification_max_abs=maxerr,verification_max_relative=maxrel,cross_platform_arithmetic_rtol=1e-14,atol=0,runs=timings))
    print('INCREMENT_BENCHMARK_COMPLETE',flush=True)
if __name__=='__main__':main()
