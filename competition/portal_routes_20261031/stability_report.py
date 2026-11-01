"""Paired seed check of one selected candidate per track; no seed selection."""
import numpy as np
import torch
from common import *
from generalization_round import OUT, ORIGINS, config
import pure_routes as pure
import scratch_core as core


def main():
    d=Data();seeds=[42,1903,2026]
    arm='larger' if TRACK=='cell30' else 'regularized_ema'
    def control_path(seed,o):
        p=OUT/'control'/f's{seed}'/str(o)/'prediction500.npy'
        return p if p.exists() else RUN/'reference_components/recover_sqrt_balanced'/f's{seed}'/str(o)/'prediction500.npy'
    rows=[];ensembles={'control':[],'larger':[]};replay=[]
    for seed in seeds:
        control=[np.load(control_path(seed,o)) for o in ORIGINS]
        larger=[np.load(OUT/arm/f's{seed}'/str(o)/'prediction250.npy') for o in ORIGINS]
        rows.append(dict(seed=seed,result=compare([evaluate(d,o,p) for o,p in zip(ORIGINS,larger)],
                                                [evaluate(d,o,p) for o,p in zip(ORIGINS,control)])))
        ensembles['control'].append(control);ensembles['larger'].append(larger)
    controls=np.mean(ensembles['control'],axis=0);largers=np.mean(ensembles['larger'],axis=0)
    for o,p in zip(ORIGINS,controls):
        expected=np.load(RUN/'reference_recovery_20261101'/f'pure_{o}.npy')
        replay.append(dict(origin=o,equal=bool(np.array_equal(p,expected)),max_difference=float(abs(p-expected).max())))
    # A fresh module is loaded here, not just reloading the original object.
    cfg=config(arm,1903)
    core.runtime(cfg.seed)
    bank,model=pure.make(cfg,d,1439)
    checkpoint=torch.load(OUT/arm/'s1903'/'1439'/'step250.pt',weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    np.testing.assert_array_equal(pure.prediction(model,bank,cfg),ensembles['larger'][1][-1])
    result=dict(arm=arm,step=250,seeds=rows,three_seed_comparison=compare([evaluate(d,o,p) for o,p in zip(ORIGINS,largers)],
               [evaluate(d,o,p) for o,p in zip(ORIGINS,controls)]),
               reference_component_replay=replay,fresh_module_reload_exact=True,
               warning='Architecture/checkpoint chosen after exploratory diagnostics. Seed replication measures optimization stability, not new independent temporal generalization.')
    write(OUT/'stability.json',result)
    print('STABILITY',result,flush=True)


if __name__=='__main__':main()
