"""CPU reload of all newly used tree/LSTM experts, with a verified strong-baseline cache."""
import argparse, sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import mean_run as run
b=run.b;ROOT=run.ROOT
sys.path.insert(0,str(b.NEXT))
import trees
_spec=importlib.util.spec_from_file_location('fusion_mean_cycle_expert',b.NEXT/'neural.py')
neural=importlib.util.module_from_spec(_spec);sys.modules[_spec.name]=neural;_spec.loader.exec_module(neural)
import lightgbm as lgb
import torch


def tree_path(kind,origin):
    if kind=='log':return b.NEXT/f'runs/selected_tree/{origin}/log_l1_l7_n300.txt'
    branch='linear_l1_l7_n150' if kind=='linear' else 'log_quantile40_l15_n150'
    return run.DIVERSE/f'runs/trees/{branch}/{origin}/model.txt'


def restore(origin,seed=42):
    data=b.Data();inp=run.load(origin,seed);history=data.values[:origin].copy()
    x=trees.extra(history,origin);x=x.reshape(-1,x.shape[-1]);raw=trees.raw(origin)
    weights={};checks=[]
    for kind in ['linear','quantile','log']:
        path=tree_path(kind,origin);weights[str(path.relative_to(ROOT.parent))]=b.sha(path)
        model=lgb.Booster(model_str=path.read_text(encoding='utf-8'))
        correction=model.predict(x,num_threads=4).reshape(289,217)
        pred=(raw+1)*(1+np.clip(correction,-.6,1))-1 if kind=='linear' else np.expm1(np.log1p(raw)+np.clip(correction,-1,1))
        pred=np.maximum(pred,0);delta=float(np.abs(pred-inp[kind]).max());assert delta==0.,(kind,origin,delta)
        checks.append({'kind':kind,'maximum_absolute_difference':delta});inp[kind]=pred
    path=b.NEXT/f'runs/neural/{b.NEURAL}/seed{seed}/{origin}/step0600.pt';weights[str(path.relative_to(ROOT.parent))]=b.sha(path)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    assert saved['identity']['code']==neural.code_hash() and saved['identity']['origin']==origin and saved['identity']['data']==data.fingerprint
    cfg=neural.Config(**saved['config']);model=neural.Model(cfg);model.load_state_dict(saved['state_dict']);model.eval()
    bank=neural.Bank(data,origin,cfg,'cpu',False);prediction=neural.infer(model,bank)
    np.testing.assert_allclose(prediction,inp['neural'],rtol=2e-4,atol=1)
    checks.append({'kind':'cycle_lstm','maximum_absolute_difference':float(np.abs(prediction-inp['neural']).max()),'relative_tolerance':2e-4,'absolute_tolerance':1})
    inp['neural']=prediction
    base=inp['strong'];groups=b.hats(base)
    original=next(r for r in b.read(run.DIVERSE/'runs/frozen.json')['selected'] if r['name']==run.CURRENT)
    deltas=[]
    for kind in ['quantile','neural']:
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(inp[kind])-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        deltas.extend([delta*groups[...,k] for k in range(5)])
    deltas.extend([base*groups[...,k] for k in range(5)])
    current=np.maximum(base+np.stack(deltas,-1)@np.array(original['coefficients']),0)
    np.testing.assert_allclose(current,inp['current'],rtol=2e-4,atol=1)
    checks.append({'kind':'current_quantile15','maximum_absolute_difference':float(np.abs(current-inp['current']).max())})
    inp['current']=current;return inp,weights,checks


def apply(recipe,inp):
    base=inp['current'];members,group_count=run.STRUCTURES[recipe['structure']]
    hats=b.hats(base);groups=hats if group_count==5 else np.eye(3)[np.digitize(base,[3e5,1e6])]
    cols=[]
    for kind in members:
        delta=np.expm1(np.log1p(base)+np.clip(np.log1p(inp[kind])-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
        cols.extend([delta*groups[...,k] for k in range(group_count)])
    cols.extend([base*hats[...,k] for k in range(5)])
    return np.maximum(base+np.stack(cols,-1)@np.array(recipe['coefficients']),0)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['verify','predict']);p.add_argument('--name',default='three_tree_cycle_5_p0.0');p.add_argument('--out',type=Path)
    args=p.parse_args();torch.set_num_threads(4);frozen=b.read(ROOT/'runs/frozen.json');records=[];hashes={}
    assert frozen['source_sha256']==b.sha(ROOT/'mean_run.py')
    origins=b.ALL+[1728] if args.command=='verify' else [1728]
    for origin in origins:
        inp,weights,checks=restore(origin);hashes.update(weights)
        recipes=frozen['selected'] if args.command=='verify' else [r for r in frozen['selected'] if r['name']==args.name]
        assert recipes
        for recipe in recipes:
            pred=apply(recipe,inp);expected=run.predict(recipe,origin)
            np.testing.assert_allclose(pred,expected,rtol=2e-4,atol=1)
            records.append({'origin':origin,'name':recipe['name'],'maximum_absolute_difference':float(np.abs(pred-expected).max()),'expert_checks':checks})
            print('CPU_RELOAD',origin,recipe['name'],records[-1]['maximum_absolute_difference'],flush=True)
    if args.command=='predict':
        assert args.out and not args.out.exists();data=b.Data();f=pd.DataFrame(pred,columns=data.columns);f.insert(0,'timestamp',data.timestamps[1728:]);args.out.parent.mkdir(parents=True,exist_ok=True);f.to_csv(args.out,index=False)
    else:
        b.write(ROOT/'runs/weight_reload_cpu.json',{'records':records,'weight_sha256':hashes,'source_sha256':b.sha(__file__),
            'scope':'Reload three new auxiliary trees and cycle LSTM from saved weights, then rebuild current quantile15 and new fusion. Frozen strong-baseline forecast cache is reused; underlying foundation/old-baseline models are not rerun.',
            'gpu_hours':0,'training_runs':0})


if __name__=='__main__':main()
