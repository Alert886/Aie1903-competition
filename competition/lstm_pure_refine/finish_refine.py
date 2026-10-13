"""Run frozen configurations unchanged; no confirmation-based reselection."""
import argparse,importlib.metadata,platform,time
import numpy as np
import pandas as pd
import torch
from refine import *
from evaluate_refine import DEV,CONF,KEYS,frozen,assess

def train_fixed(row,origins,seeds):
    for seed in seeds:
        cfg=Config(**row['config']);cfg.seed=seed
        for o in origins:
            p=ROOT/f'runs/models/{cfg.name}/seed{seed}/{o}/prediction{row["steps"]:04}.npy'
            if p.exists():continue
            train(cfg,o,(row['steps'],))

def confirmation_training():
    for row in frozen()['selected']:train_fixed(row,CONF,[42])

def stability():
    row=frozen()['selected'][0]
    assert row['mean_ratio']<1 or row['improved_folds']>0,'No meaningful development gains: no extra GPU training'
    train_fixed(row,DEV+CONF+[1728],[42,1903,2026]);rows=[];members=[]
    for seed in [42,1903,2026]:
        preds={o:np.load(ROOT/f'runs/models/{row["config"]["name"]}/seed{seed}/{o}/prediction{row["steps"]:04}.npy') for o in DEV+CONF+[1728]}
        rows.append({'seed':seed,**assess(preds,DEV+CONF)});members.append(preds)
    mean={o:np.mean([p[o] for p in members],axis=0) for o in DEV+CONF+[1728]}
    rows.append({'seed':'equal_average',**assess(mean,DEV+CONF)})
    data=Data()
    for seed,preds in list(zip([42,1903,2026],members))+[('equal_average',mean)]:
        out=ROOT/f'runs/final/{seed}';out.mkdir(parents=True,exist_ok=True)
        for o,p in preds.items():np.save(out/f'{o}.npy',p)
        assert preds[1728].shape==(289,217) and np.isfinite(preds[1728]).all() and (preds[1728]>=0).all()
        frame=pd.DataFrame(preds[1728],columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:].astype(str));frame.to_csv(out/'candidate.csv',index=False)
    write_json(ROOT/'runs/stability.json',rows)
    for r in rows:print('STABILITY',r['seed'],'gain',100*(1-r['mean_ratio']),'five_mean',r['five_mean_improved'],'improved_folds',r['improved_folds'],'strong_gap',100*(r['strong_mean_ratio']-1),flush=True)

def verify_reload():
    runtime();row=frozen()['selected'][0];checks=[]
    with Ledger():
        for o in DEV+CONF+[1728]:
            path=ROOT/f'runs/models/{row["config"]["name"]}/seed42/{o}/step{row["steps"]:04}.pt'
            model,bank=load(path,o);pred=infer(model,bank);expected=np.load(path.with_name(f'prediction{row["steps"]:04}.npy'))
            np.testing.assert_allclose(pred,expected,rtol=2e-6,atol=.1)
            changed=Data();changed.values[o:]*=101;other=Bank(changed,o,model.cfg,'cuda',training=False)
            np.testing.assert_array_equal(pred,infer(model,other))
            checks.append({'origin':o,'maximum_absolute_difference':float(abs(pred-expected).max()),'prefix_prediction_invariance':True,'checkpoint_sha256':sha(path)})
        samples=[]
        for _ in range(3):infer(model,bank)
        for _ in range(20):
            torch.cuda.synchronize();start=time.perf_counter();infer(model,bank);torch.cuda.synchronize();samples.append(time.perf_counter()-start)
    write_json(ROOT/'runs/reload.json',{'checks':checks,'median_seconds':float(np.median(samples)),'p95_seconds':float(np.percentile(samples,95)),
       'samples':samples,'scope':'Pure neural prediction 217x289; history resident on GPU, load and preparation excluded',
       'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'cudnn_deterministic':torch.backends.cudnn.deterministic,
       'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32})
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['confirmation_training','stability','verify_reload']);a=p.parse_args();globals()[a.mode]()
