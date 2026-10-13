"""Reproduce frozen experimental candidates using saved models; never retrain during prediction."""
import argparse,time
from support import *
import torch
import lightgbm as lgb
from speed import load as load_previous,measure
from trees import extra
from finalize import check_frozen,apply_recipe


def load(name,origin,device):
    frozen=check_frozen();selected=next(r for r in frozen['selected'] if r['name']==name);recipe=selected['recipe']
    before,fast=load_previous(origin,device);data=Data()
    tree=lgb.Booster(model_str=(ROOT/f'runs/selected_tree/{origin}/{recipe["member"]}.txt').read_text(encoding='utf-8'))
    def run():
        base=fast();fx=extra(data.values[:origin],origin)
        delta=tree.predict(fx.reshape(-1,fx.shape[-1]),num_threads=4).reshape(289,217)
        aux=np.maximum(np.expm1(np.log1p(raw(origin))+np.clip(delta,-1,1)),0)
        return apply_recipe(recipe,base,aux,origin)
    return before,fast,run


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',default='log_l1_l7_n300_spareM6');parser.add_argument('--device',default='cpu')
    parser.add_argument('--out',type=Path);parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--experimental',action='store_true',help='Required: these recipes failed the per-origin four-metric rule')
    a=parser.parse_args()
    if not a.experimental:parser.error('Unqualified experimental recipe. Use inference.py for the unchanged best, or explicitly pass --experimental.')
    torch.set_num_threads(4)
    begin=time.perf_counter();before,fast,run=load(a.candidate,1728,a.device);prediction=run()
    if a.device=='cuda':torch.cuda.synchronize()
    cold=time.perf_counter()-begin;data=Data();import pandas as pd
    expected=pd.read_csv(ROOT/f'runs/experimental_final/{a.candidate}_candidate.csv')[data.columns].to_numpy()
    np.testing.assert_allclose(prediction,expected,rtol=2e-4,atol=1.)
    result={'name':a.candidate,'device':a.device,'reload_pass':True,'max_abs_difference':float(np.abs(prediction-expected).max()),'cold_seconds':cold}
    if a.benchmark:
        result.update(previous=measure(before,a.device),previous_shared_features=measure(fast,a.device),candidate=measure(run,a.device),
            scope='All per-call history feature construction, old tree, three old LSTMs, new residual tree and calibration. Foundation forecast cache is used; foundation inference excluded and required separately.')
    if a.out:
        assert not a.out.exists();f=pd.DataFrame(prediction,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:]);f.to_csv(a.out,index=False)
    write_json(ROOT/f'runs/reload_{a.device}_{a.candidate}.json',result);print(result,flush=True)


if __name__=='__main__':main()
