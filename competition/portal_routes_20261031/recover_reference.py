"""Rebuild missing latest-candidate components without reselecting any weights.

Recipes transcribed from the preceding research record; compare the final array
to the locally preserved CSV before calling this an exact reconstruction.
"""
import argparse
import dataclasses
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, RUN, TRACK, Data, read, write, evaluate, compare
import baseline
import pure_routes as pure

ORIGINS = [576,720,864,1008,1152,1439,1728]
SEEDS = [42,1903,2026]
OUT = RUN/'reference_recovery_20261101'


def pure_component(origin):
    source = 'refine_smooth_1.0' if TRACK=='cell30' else 'sqrt_balanced'
    base = next(c for c in pure.configurations() if c.name==source)
    values=[]
    for seed in SEEDS:
        # The diagnostic control is exactly the same training configuration.
        q=RUN/'generalization_20261101/control'/f's{seed}'/str(origin)/'prediction500.npy'
        if q.exists():
            values.append(np.load(q))
        else:
            cfg=dataclasses.replace(base,name='recover_'+source,seed=seed)
            pure.train(cfg,origin,(100,250,500),'reference_components')
            values.append(np.load(RUN/'reference_components'/cfg.name/f's{seed}'/str(origin)/'prediction500.npy'))
    return np.mean(values,axis=0)


def cell_timesfm():
    import torch
    from experts import base_variants as variants
    torch.set_num_threads(4)
    torch.manual_seed(42)
    variants.MODELROOT=Path(os.environ['AIE_MODELS'])
    model=variants.model_load('timesfm')
    data=Data()
    for origin in ORIGINS:
        path=OUT/f'timesfm_log_{origin}.npy'
        if path.exists():continue
        q,levels=variants.predict(model,'timesfm',data,origin,dict(name='log1p_c1152',transform='log1p',context=1152))
        assert np.isclose(levels[3],.4) and np.isclose(levels[4],.5)
        np.save(path,.5*(q[3]+q[4]))
    del model
    torch.cuda.empty_cache()


def reconstruct():
    data=Data()
    OUT.mkdir(parents=True,exist_ok=True)
    if TRACK=='cell30':
        cell_timesfm()
    else:
        import foundation_base
        foundation_base.run()
    scores=[]
    for origin in ORIGINS:
        r=pure_component(origin)
        if TRACK=='cell30':
            old=ROOT.parent/'portal_cell30_20261031'
            b=np.load(old/'followup/runs'/f'prediction_{origin}.npy')
            z=np.log1p(data.values[:origin])
            changes=np.clip(z[-288:]-z[-576:-288],-np.log(3),np.log(3))
            # Preserve the ORIGINAL exporter: blocks anchored at dataset row0
            # (23:50), not clock-hour boundaries. Changing this breaks replay.
            past_slot=((np.arange(origin-288,origin)%288)*6)//288
            future_slot=(((origin+np.arange(289))%288)*6)//288
            v6=np.stack([np.minimum(.5*np.var(changes[past_slot==j],axis=0),1) for j in range(6)])
            v=v6[future_slot]
            volatility=b*np.exp(np.clip(-2*(v-v.mean(axis=1,keepdims=True)),-np.log(1.5),np.log(1.5)))
            timesfm=np.load(OUT/f'timesfm_log_{origin}.npy')
            clip=lambda p:np.clip(p-b,-.25*b,.25*b)
            p=b+.05*clip(volatility)+.06*clip(timesfm)+.06/(1+(b/5e5)**2)*clip(r)
            np.save(OUT/f'first_{origin}.npy',b)
        else:
            from fusion_routes.suite import clockbase
            c=clockbase(data.values,origin)
            all_p={}
            for name in ['mq_peer','point_direct']:
                base=next(x for x in baseline.configs() if x.name==name)
                for seed in SEEDS:
                    cfg=dataclasses.replace(base,seed=seed)
                    baseline.train(cfg,origin)
                    for step in [100,250,500]:
                        all_p[name,seed,step]=np.load(RUN/f'scratch/{name}/s{seed}/{origin}/prediction{step}.npy')
            def first(seeds):
                p=.995*c
                for name,step,w in [('mq_peer',250,.19248373245771647),('mq_peer',500,.2),('point_direct',250,.2),('mq_peer',100,.2)]:
                    q=np.mean([all_p[name,s,step] for s in seeds],axis=0)
                    p=p+w*np.clip(q-c,-.5*c,.5*c)
                return p
            b=first([42]);b3=first(SEEDS)
            p=.8*(.25*b3+.75*b)+.1*c+.1*r
            np.save(OUT/f'first_{origin}.npy',b)
        np.save(OUT/f'pure_{origin}.npy',r)
        np.save(OUT/f'latest_{origin}.npy',p)
        if origin<1728:scores.append(evaluate(data,origin,p))
        print('REFERENCE',TRACK,origin,flush=True)
    preserved=pd.read_csv(ROOT/'submissions_20261031'/f'{TRACK}_anti_overfit_fusion_submission.csv').iloc[:,1:].to_numpy()
    first_name='cell_30_submission.csv' if TRACK=='cell30' else 'grid_273_submission.csv'
    first_saved=pd.read_csv(ROOT/'submissions_20261031'/first_name).iloc[:,1:].to_numpy()
    def check(actual,expected):
        return dict(close=bool(np.allclose(actual,expected,rtol=1e-5,atol=1e-4)),
                    max_absolute_difference=float(np.max(abs(actual-expected))),
                    mean_relative_difference=float(np.mean(abs(actual-expected)/np.maximum(abs(expected),1))))
    refs=[evaluate(data,o,np.load(OUT/f'first_{o}.npy')) for o in ORIGINS[:-1]]
    result=dict(track=TRACK,first_csv_replay=check(np.load(OUT/'first_1728.npy'),first_saved),
                latest_csv_replay=check(p,preserved),scores=scores,relative_to_first=compare(scores,refs),
                status='reconstructed; comparison to preserved CSV required; historical labels already exposed')
    write(OUT/'result.json',result)
    print('RECOVERY_RESULT',result,flush=True)


if __name__=='__main__':
    reconstruct()
