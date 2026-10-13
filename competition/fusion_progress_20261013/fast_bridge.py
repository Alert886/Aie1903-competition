"""Reload the fixed three-seed bridge, with shared current and raw-history features."""
from pathlib import Path
import argparse,importlib.util,sys,time
import numpy as np
import pandas as pd
import torch
import fast_bundle as bundle
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fusion_pure_bridge'))
import bridge_confirm as bridge
spec=importlib.util.spec_from_file_location('fast_bridge_pure',ROOT.parent/'lstm_pure_refine/refine.py')
pure=importlib.util.module_from_spec(spec);sys.modules[spec.name]=pure;spec.loader.exec_module(pure)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path);parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--compiled',action='store_true');parser.add_argument('--benchmark',action='store_true');a=parser.parse_args()
    assert not a.out or not a.out.exists()
    start=time.perf_counter();pure.runtime();torch.set_num_threads(4);origin=1728
    frozen=bridge.b.read(bridge.ROOT/'runs/frozen.json')
    assert frozen['source_sha256']==bridge.b.sha(bridge.ROOT/'bridge_dev.py')
    recipe=next(r for r in frozen['selected'] if r['pure_candidate']=='smooth64_q45@150')
    run,_,weights=bundle.build(origin,a.compiled,a.device)
    data=pure.Data();models=[];weight_paths=[]
    for seed in [42,1903,2026]:
        path=pure.ROOT/f'runs/models/smooth64_q45/seed{seed}/{origin}/step0150.pt'
        model,bank=pure.load(path,origin,a.device);models.append(model);weight_paths.append(path)
        np.testing.assert_allclose(pure.infer(model,bank),np.load(path.with_name('prediction0150.npy')),rtol=3e-6 if a.device=='cuda' else 3e-4,atol=.1 if a.device=='cuda' else 1)
    configs=[{k:v for k,v in vars(m.cfg).items() if k!='seed'} for m in models]
    assert configs[0]==configs[1]==configs[2]
    def predict():
        base=run('current')
        bank=pure.Bank(data,origin,models[0].cfg,a.device,training=False)
        # Clipping is nonlinear: apply separately before averaging bridge outputs.
        return np.mean([bridge.apply(recipe,base,pure.infer(m,bank)) for m in models],axis=0)
    pred=predict()
    expected=np.load(bridge.ROOT/f'runs/seed_predictions/{recipe["name"]}/equal_average/{origin}.npy')
    np.testing.assert_allclose(pred,expected,rtol=3e-6 if a.device=='cuda' else 3e-4,atol=.1 if a.device=='cuda' else 1)
    result={'candidate':'three_seed_bridge','device':a.device,'compiled':a.compiled,
        'cold_including_verification_seconds':time.perf_counter()-start,'source_sha256':pure.sha(__file__),
        'frozen_sha256':pure.sha(bridge.ROOT/'runs/frozen.json'),'added_weights_sha256':[pure.sha(p) for p in weight_paths],
        'baseline_weights':weights,'max_absolute_cached_prediction_difference':float(abs(pred-expected).max()),
        'scope':'Per-call history features for current and added pure models, all saved tree/LSTM forwards, and fusion. Foundation forecasts cached and excluded.'}
    if a.benchmark:
        if a.device=='cuda':torch.cuda.reset_peak_memory_stats()
        result['current']=bundle.p.measure(lambda:run('current'),a.device)
        result['bridge']=bundle.p.measure(predict,a.device)
        if a.device=='cuda':result['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
    if a.out:
        assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
        df=pd.DataFrame(pred,columns=data.columns);df.insert(0,'timestamp',data.timestamps[origin:])
        a.out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.out,index=False)
        result['csv_sha256']=pure.sha(a.out)
    result['elapsed_seconds']=time.perf_counter()-start
    pure.write_json(ROOT/f'runs/bridge_{a.device}_{"compiled" if a.compiled else "eager"}.json',result)
    print({k:v for k,v in result.items() if k in ['elapsed_seconds','max_absolute_cached_prediction_difference']})

if __name__=='__main__':main()
