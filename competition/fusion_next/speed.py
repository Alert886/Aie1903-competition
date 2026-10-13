"""Identical frozen weights with shared per-origin features across the three LSTM seeds."""
import argparse,importlib.util,time
from support import *
import torch
import lightgbm as lgb
from cpu_models import features
from finish import apply


def load(origin,device):
    spec=importlib.util.spec_from_file_location('previous_frontier_predict',PARENT/'predict_candidate.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    baseline,entries=old.load(origin,device)
    from research.data import Bank
    from research.model import decode
    data=Data();frozen=read_json(PARENT/'runs/frozen.json')
    tree=lgb.Booster(model_str=(PARENT/f'runs/final_models/{origin}/tree.txt').read_text(encoding='utf-8'))
    for model,saved,_ in entries:assert saved['scaler']==entries[0][1]['scaler']
    def run():
        first,saved,_=entries[0]
        bank=Bank(data,origin,first.cfg,device,saved['scaler'],True)
        batch=bank.batch(torch.arange(217,device=device),True)
        predictions=[]
        with torch.inference_mode():
            for model,_,_ in entries:
                assert model.cfg.precision=='fp32'
                predictions.append(decode(model(batch).float(),batch,model.cfg).cpu().numpy().T.astype('float64'))
        lstm=np.mean(predictions,axis=0)
        x=features(data.values[:origin],origin)
        delta=tree.predict(x.reshape(-1,x.shape[-1]),num_threads=4).reshape(289,217)
        tree_p=np.maximum(np.expm1(np.log1p(raw(origin))+np.clip(delta,-1,1)),0)
        return apply(enhanced(origin),tree_p,lstm,frozen['selection']['coefficients'])
    return baseline,run


def measure(run,device):
    sync=lambda:torch.cuda.synchronize() if device=='cuda' else None
    for _ in range(3):run();sync()
    times=[]
    for _ in range(20):
        sync();start=time.perf_counter();run();sync();times.append(time.perf_counter()-start)
    return {'median_seconds':float(np.median(times)),'p95_seconds':float(np.percentile(times,95)),'samples':times}


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(4)
    start=time.perf_counter();old,new=load(1728,a.device);old_p=old();new_p=new()
    if a.device=='cuda':torch.cuda.synchronize()
    cold=time.perf_counter()-start
    np.testing.assert_allclose(old_p,new_p,rtol=2e-6,atol=.05)
    check={'maximum_absolute_difference':float(np.abs(old_p-new_p).max()),'comparison_tolerance':{'rtol':2e-6,'atol':.05},'reload_pass':True}
    before=measure(old,a.device);after=measure(new,a.device)
    result={'device':a.device,'cold_both_models_seconds':cold,'old':before,'shared_features':after,
        'speedup':before['median_seconds']/after['median_seconds'],'seconds_reduction_percent':100*(1-after['median_seconds']/before['median_seconds']),
        'check':check,'scope':'Full 217x289 tree + three LSTMs + gate including per-call history feature construction. Verified foundation forecast cache used; foundation-model inference is required separately and excluded.'}
    write_json(ROOT/f'runs/speed_{a.device}.json',result);print(result,flush=True)


if __name__=='__main__':
    with Budget(ROOT/'runs/budget.json','final'):main()
