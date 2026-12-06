"""Reload a frozen bridge on CPU, including upstream current and pure-model weights."""
from pathlib import Path
import argparse,importlib.util,sys
import numpy as np
import pandas as pd
import torch
import bridge_confirm as c
b=c.b;ROOT=c.ROOT;known=c.known


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod


pure=module('bridge_pure_refine',c.PURE/'refine.py')
current=module('bridge_current_reload',ROOT.parent/'fusion_mean_next/reconstruct.py')


def restore(recipe,origin,base=None,check_prefix=False,seed=42):
    candidate=c.candidates()[recipe['pure_candidate']]
    path=c.pure_path(candidate,origin,seed).with_name('step0150.pt')
    assert pure.source_hash()==candidate['frozen_identity']['source']
    model,bank=pure.load(path,origin,'cpu');prediction=pure.infer(model,bank)
    expected_pure=np.load(c.pure_path(candidate,origin,seed));np.testing.assert_allclose(prediction,expected_pure,rtol=3e-4,atol=1)
    if check_prefix:
        changed=pure.Data();changed.values[origin:]*=97
        another=pure.Bank(changed,origin,model.cfg,'cpu',training=False)
        np.testing.assert_array_equal(prediction,pure.infer(model,another))
        np.testing.assert_array_equal(pure.seasonal(changed.values,origin)[0],pure.seasonal(changed.values,origin)[288])
        model2,bank2=pure.load(path,origin,'cpu');np.testing.assert_array_equal(prediction,pure.infer(model2,bank2))
    if base is None:base=current.restore(origin)[0]['current']
    out=c.apply(recipe,base,prediction);expected=c.predict(recipe,origin,seed);np.testing.assert_allclose(out,expected,rtol=3e-4,atol=1)
    record={'name':recipe['name'],'origin':origin,'seed':seed,'maximum_pure_reload_difference':float(abs(prediction-expected_pure).max()),
        'maximum_bridge_reload_difference':float(abs(out-expected).max()),'prefix_invariant':bool(check_prefix),'step289_season_checked':bool(check_prefix),
        'repeat_weight_reload_exact':bool(check_prefix),'weight_path':str(path),'weight_sha256':b.sha(path)}
    return out,record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['verify','predict']);parser.add_argument('--name',default='smooth64_q45@150_g5_p0.01');parser.add_argument('--out',type=Path)
    parser.add_argument('--seed',choices=['42','1903','2026','mean'],default='42')
    args=parser.parse_args();torch.set_num_threads(4);frozen=b.read(ROOT/'runs/frozen.json');manifest=b.read(ROOT/'confirmation_inputs.json');rows=[]
    if args.command=='verify':
        for origin in b.ALL+[1728]:
            base=current.restore(origin)[0]['current']
            for recipe in frozen['selected']:
                for seed in [42,1903,2026]:
                    if str(origin) not in manifest['models'][recipe['pure_candidate']][str(seed)]:continue
                    pred,row=restore(recipe,origin,base,check_prefix=origin!=1728,seed=seed);rows.append(row)
                    print('CPU_RELOAD',recipe['name'],origin,seed,row['maximum_bridge_reload_difference'],flush=True)
        b.write(ROOT/'runs/weight_reload_cpu_all_seeds.json',{'records':rows,'source_sha256':b.sha(__file__),'frozen_sha256':b.sha(ROOT/'runs/frozen.json'),
            'scope':'Reload current quantile15 auxiliary trees/cycle and added pure LSTM. Strong-baseline forecast remains an audited cache; foundation models are not rerun.',
            'absolute_tolerance':1,'relative_tolerance':3e-4,'training_runs':0,'gpu_hours':0})
    else:
        recipe=next(r for r in frozen['selected'] if r['name']==args.name);assert args.out and not args.out.exists()
        seeds=[42,1903,2026] if args.seed=='mean' else [int(args.seed)]
        base=current.restore(1728)[0]['current'];preds=[];records=[]
        for seed in seeds:
            p,row=restore(recipe,1728,base,seed=seed);preds.append(p);records.append(row)
        pred=np.mean(preds,axis=0);data=b.Data();frame=pd.DataFrame(pred,columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:])
        assert frame.shape==(289,218) and np.isfinite(pred).all() and (pred>=0).all();args.out.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(args.out,index=False)
        b.write(args.out.with_suffix('.json'),{'name':recipe['name'],'seeds':seeds,'method':'Equal arithmetic average of frozen per-seed bridge predictions; no fitting or seed choice.',
            'records':records,'csv_sha256':b.sha(args.out)})


if __name__=='__main__':main()
