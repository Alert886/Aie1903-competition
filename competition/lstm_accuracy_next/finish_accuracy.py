"""Frozen recipes, independent seeds, exported predictions; no CONF reselection."""
import argparse,importlib.metadata,platform
import numpy as np
import pandas as pd
import torch
from accuracy import *
from evaluate_accuracy import DEV,CONF,KEYS,frozen,assess,prediction_path

def train_fixed(row,origins,seeds):
    for seed in seeds:
        cfg=Config(**row['config']);cfg.seed=seed
        for o in origins:
            p=prediction_path(row,o,seed)
            if p.exists():
                identity=read_json(p.parent/'complete.json')['identity']
                assert identity['source']==source_hash() and identity['data']==Data().fingerprint
                continue
            train(cfg,o,(row['steps'],))

def confirmation_training():
    for row in frozen()['selected']:train_fixed(row,CONF,[42])

def stability():
    f=frozen()
    # All three head families and weights were selected on DEV, before CONF.
    for row in f['selected']:train_fixed(row,DEV+CONF+[1728],[42,1903,2026])
    rows=[];family_means=[]
    for ri,row in enumerate(f['selected']):
        members=[]
        for seed in [42,1903,2026]:
            preds={o:np.load(prediction_path(row,o,seed)) for o in DEV+CONF+[1728]}
            rows.append({'member':ri,'name':row['name'],'seed':seed,**assess(preds,DEV+CONF)})
            members.append(preds)
        mean={o:np.mean([p[o] for p in members],0) for o in DEV+CONF+[1728]};family_means.append(mean)
        rows.append({'member':ri,'name':row['name'],'seed':'equal_average',**assess(mean,DEV+CONF)})
        for seed,p in list(zip([42,1903,2026],members))+[('equal_average',mean)]:export(p,ROOT/f'runs/final/member{ri}/{seed}')
    seed_ensembles=[]
    for seed in [42,1903,2026]:
        pred={o:sum(w*np.load(prediction_path(r,o,seed)) for w,r in zip(f['ensemble']['weights'],f['selected'])) for o in DEV+CONF+[1728]}
        rows.append({'member':'ensemble','name':'frozen_structure_ensemble','seed':seed,**assess(pred,DEV+CONF)})
        export(pred,ROOT/f'runs/final/ensemble/{seed}');seed_ensembles.append(pred)
    combined={o:np.mean([p[o] for p in seed_ensembles],0) for o in DEV+CONF+[1728]}
    rows.append({'member':'ensemble','name':'frozen_structure_ensemble','seed':'equal_average',**assess(combined,DEV+CONF)})
    export(combined,ROOT/'runs/final/ensemble/equal_average');write_json(ROOT/'runs/stability.json',rows)
    print('Stability completed for three frozen families and the fixed structure ensemble.',flush=True)

def export(preds,out):
    data=Data();out.mkdir(parents=True,exist_ok=True)
    for o,p in preds.items():
        assert p.shape==(289,217) and np.isfinite(p).all() and (p>=0).all()
        np.save(out/f'{o}.npy',p)
    frame=pd.DataFrame(preds[1728],columns=data.columns)
    frame.insert(0,'timestamp',data.timestamps[1728:].astype(str));frame.to_csv(out/'candidate.csv',index=False)

def verify_reload():
    runtime();checks=[]
    with Ledger():
        for ri,row in enumerate(frozen()['selected']):
            for seed in [42,1903,2026]:
                for o in DEV+CONF+[1728]:
                    path=prediction_path(row,o,seed).with_name(f'step{row["steps"]:04}.pt')
                    model,bank=load(path,o);pred=infer(model,bank);expected=np.load(prediction_path(row,o,seed))
                    np.testing.assert_allclose(pred,expected,rtol=2e-6,atol=.1)
                    changed=Data();changed.values[o:]*=101
                    other=Bank(changed,o,model.cfg,'cuda',training=False)
                    np.testing.assert_array_equal(pred,infer(model,other))
                    checks.append({'member':ri,'seed':seed,'origin':o,'maximum_absolute_difference':float(abs(pred-expected).max()),
                        'prefix_prediction_invariance':True,'checkpoint_sha256':sha(path)})
    write_json(ROOT/'runs/reload.json',{'checks':checks,'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
        'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32})
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})
    print('All 63 frozen checkpoints reloaded and prefix-tested; no timing benchmark.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['confirmation_training','stability','verify_reload']);a=p.parse_args();globals()[a.mode]()
