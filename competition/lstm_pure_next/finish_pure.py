"""Execute only frozen configurations, record stability, export experimental pure models."""
import argparse, dataclasses, importlib.metadata, platform, time
import numpy as np
import pandas as pd
import torch
from pure_lstm import *
from evaluate_pure import DEV, CONF, KEYS, frozen, assess

def run_selected(row,origins,seeds):
    for seed in seeds:
        cfg=Config(**row['config']);cfg.seed=seed
        for origin in origins:
            path=ROOT/f'runs/models/{cfg.name}/seed{seed}/{origin}/prediction{row["steps"]:04}.npy'
            if path.exists():continue
            train(cfg,origin,(row['steps'],))

def confirmation_training():
    for row in frozen()['selected']:run_selected(row,CONF,[42])

def stability():
    row=frozen()['selected'][0];run_selected(row,DEV+CONF+[1728],[42,1903,2026])
    rows=[];predictions=[]
    for seed in [42,1903,2026]:
        p={o:np.load(ROOT/f'runs/models/{row["config"]["name"]}/seed{seed}/{o}/prediction{row["steps"]:04}.npy') for o in DEV+CONF+[1728]}
        predictions.append(p);rows.append({'seed':seed,**assess(p,DEV+CONF)})
    ensemble={o:np.mean([p[o] for p in predictions],axis=0) for o in DEV+CONF+[1728]}
    rows.append({'seed':'equal_average',**assess(ensemble,DEV+CONF)})
    for seed,preds in list(zip([42,1903,2026],predictions))+[('equal_average',ensemble)]:
        out=ROOT/f'runs/final/{seed}';out.mkdir(parents=True,exist_ok=True)
        for o,p in preds.items():np.save(out/f'{o}.npy',p)
        data=Data();frame=pd.DataFrame(preds[1728],columns=data.columns);frame.insert(0,'timestamp',data.timestamps[1728:].astype(str))
        assert frame.shape==(289,218) and np.isfinite(frame[data.columns]).all().all() and (frame[data.columns]>=0).all().all()
        frame.to_csv(out/'candidate.csv',index=False)
    write_json(ROOT/'runs/stability.json',rows)
    for r in rows:print('STABILITY',r['seed'],'gain',100*(1-r['mean_ratio']),'wins',[f['wins'] for f in r['folds']],'fusion_worse',100*(r['fusion_mean_ratio']-1))

def verify_reload():
    torch.set_num_threads(4);row=frozen()['selected'][0];results=[]
    with Ledger():
        for origin in DEV+CONF+[1728]:
            path=ROOT/f'runs/models/{row["config"]["name"]}/seed42/{origin}/step{row["steps"]:04}.pt'
            model,bank=load(path,origin);p=infer(model,bank)
            expected=np.load(path.with_name(f'prediction{row["steps"]:04}.npy'))
            np.testing.assert_allclose(p,expected,rtol=2e-6,atol=.1)
            results.append({'origin':origin,'maximum_absolute_difference':float(abs(p-expected).max()),'checkpoint_sha256':sha(path)})
        # Time only the pure model: full 217x289 GPU execution with resident history.
        samples=[]
        for _ in range(3):infer(model,bank)
        for _ in range(20):
            torch.cuda.synchronize();t=time.perf_counter();infer(model,bank);torch.cuda.synchronize();samples.append(time.perf_counter()-t)
    write_json(ROOT/'runs/reload.json',{'checks':results,'median_seconds':float(np.median(samples)),'p95_seconds':float(np.percentile(samples,95)),
        'samples':samples,'runtime_scope':'Pure neural inference with history tensors resident; loading and history preprocessing excluded.',
        'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn_deterministic':torch.backends.cudnn.deterministic,
        'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
        'source_sha256':source_hash()})
    packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    write_json(ROOT/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'packages':packages})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['confirmation_training','stability','verify_reload']);a=p.parse_args();globals()[a.mode]()
