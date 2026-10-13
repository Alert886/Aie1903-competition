"""Fixed-recipe seed audit, weight reload, CSV export. No fitting/selection here."""
from pathlib import Path
import argparse, importlib.util, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import accuracy_run as a
b=a.b;ROOT=a.ROOT

def frozen():
    a.verify_registration();f=b.read(ROOT/'runs/frozen.json')
    assert f['source_sha256']==a.source_hashes() and f['protocol_sha256']==b.sha(ROOT/'protocol.json')
    protocol=b.read(ROOT/'protocol.json')
    assert protocol['reference_manifest_sha256']==b.sha(a.HOME/'lstm_scratch/runs/main/reference/manifest.json')
    assert protocol['old_frozen_sha256']==b.sha(a.HOME/'fusion_balanced/followup_diverse/runs/frozen.json')
    return f

def apply(recipe,base,expert):
    hats=b.hats(base)
    delta=np.expm1(np.log1p(base)+np.clip(np.log1p(expert)-np.log1p(base),-np.log(1.5),np.log(1.5)))-base
    d=np.concatenate([delta[...,None]*hats,base[...,None]*hats],axis=-1)
    return np.maximum(base+d@np.asarray(recipe['coefficients']),0)

def restore_expert(config,origin,seed=42):
    history=b.Data().values[:origin].copy();out=a.expert_dir(config,origin,seed)
    record=b.read(out/'complete.json');path=out/'model.txt'
    assert record['source_sha256']==a.source_hashes() and record['model_sha256']==b.sha(path)
    model=lgb.Booster(model_str=path.read_text(encoding='utf8'))
    x=a.features(history,origin,config['family'])
    d=model.predict(x.reshape(-1,x.shape[-1]),num_iteration=config['step'],num_threads=4).reshape(289,217)
    pred=a.decode(d,a.raw(origin),history,config['objective'])
    original=np.load(a.expert_path(config,origin,seed));np.testing.assert_array_equal(pred,original)
    return pred,{'path':str(path.relative_to(a.HOME)),'sha256':b.sha(path),'maximum_absolute_difference':float(np.abs(pred-original).max())}

def restore_current(origin):
    path=a.HOME/'fusion_mean_next/reconstruct.py'
    spec=importlib.util.spec_from_file_location('accuracy_current_reconstruction',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    import torch
    torch.set_num_threads(4)
    inp,weights,checks=module.restore(origin,seed=42)
    return inp['current'],weights,checks

def seed_audit():
    f=frozen();target=ROOT/'runs/seed_sensitivity.json';assert not target.exists()
    rows=[]
    for recipe in f['selected']:
        arrays={}
        for seed in [42,1903,2026]:
            for origin in b.ALL+[1728]:
                a.train(recipe['config'],origin,seed)
            ps={o:a.predict(recipe,o,seed) for o in b.ALL+[1728]};arrays[seed]=ps
            folder=ROOT/f"runs/seed_predictions/{recipe['name']}/{seed}";folder.mkdir(parents=True,exist_ok=True)
            for o,p in ps.items():np.save(folder/f'{o}.npy',p)
            row=a.mean.report(ps,b.ALL);row.update(name=recipe['name'],seed=seed);rows.append(row)
        ps={o:np.mean([arrays[s][o] for s in arrays],axis=0) for o in b.ALL+[1728]}
        folder=ROOT/f"runs/seed_predictions/{recipe['name']}/equal_average";folder.mkdir(parents=True,exist_ok=True)
        for o,p in ps.items():np.save(folder/f'{o}.npy',p)
        row=a.mean.report(ps,b.ALL);row.update(name=recipe['name'],seed='equal_average_diagnostic_only');rows.append(row)
    b.write(target,{'created_unix':time.time(),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),'source_sha256':b.sha(__file__),
                    'current_reference_seed':42,'seeds_changed':'Only the newly trained residual tree, never the current anchor or gate.',
                    'aggregation':'Average final per-seed bounded mixture predictions, not raw experts before clipping.',
                    'results':rows})
    print('SEED AUDIT saved without retuning.',flush=True)

def verify():
    f=frozen();rows=[]
    for recipe in f['selected']:
        for seed in [42,1903,2026]:
            for origin in b.ALL+[1728]:
                expert,record=restore_expert(recipe['config'],origin,seed)
                base=a.mean.load(origin)['current'];pred=apply(recipe,base,expert);expected=a.predict(recipe,origin,seed)
                np.testing.assert_array_equal(pred,expected)
                rows.append(dict(name=recipe['name'],seed=seed,origin=origin,weight=record,mixture_maximum_difference=float(np.abs(pred-expected).max())))
    b.write(ROOT/'runs/weight_reload.json',{'records':rows,'source_sha256':b.sha(__file__),'current_anchor':'Hash-verified current prediction cache; CLI predict also reconstructs current auxiliary tree/cycle weights.'})
    print('EXACT WEIGHT RELOADS',len(rows),flush=True)

def export_csv(pred,target):
    assert pred.shape==(289,217) and np.isfinite(pred).all() and (pred>=0).all()
    data=b.Data();target=Path(target);assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:]);frame.to_csv(target,index=False)
    check=pd.read_csv(target,parse_dates=['timestamp']);assert check.shape==(289,218) and check.columns.tolist()==['timestamp',*data.columns]
    assert pd.DatetimeIndex(check.timestamp).equals(data.timestamps[1728:]);np.testing.assert_allclose(check[data.columns],pred,rtol=1e-14,atol=1e-8)
    return {'path':str(target),'sha256':b.sha(target),'rows':289,'target_columns':217,'finite_nonnegative':True,'schema_valid':True}

def predict(name,seed,out):
    recipe=next(r for r in frozen()['selected'] if r['name']==name)
    base,weights,checks=restore_current(1728)
    seeds=[42,1903,2026] if seed=='mean' else [int(seed)]
    ps=[];records=[]
    for s in seeds:
        expert,record=restore_expert(recipe['config'],1728,s);records.append(record)
        ps.append(apply(recipe,base,expert))
    pred=np.mean(ps,axis=0);cached=np.mean([a.predict(recipe,1728,s) for s in seeds],axis=0)
    np.testing.assert_allclose(pred,cached,rtol=2e-4,atol=1)
    record=export_csv(pred,out);record.update(name=name,seeds=seeds,tree_weights=records,current_weights=weights,current_checks=checks,
                                          maximum_current_cpu_rounding_difference=float(np.abs(pred-cached).max()))
    b.write(Path(out).with_suffix('.json'),record);print('CSV',record['path'],record['sha256'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['seeds','verify','predict']);p.add_argument('--name');p.add_argument('--seed',default='42',choices=['42','1903','2026','mean']);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.command=='seeds':seed_audit()
    elif args.command=='verify':verify()
    else:
        assert args.name and args.out
        predict(args.name,args.seed,args.out)
