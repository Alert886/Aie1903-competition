"""Check same-seed legacy training repeatability without changing its runtime."""
import os
os.environ['TRACK']='cell30'
from common import *
import pure_routes as pure,dataclasses
OUT=ROOT.parent/'round27_cell30_20261103'
cfgs={c.name:c for c in pure.configurations()};rows=[]
for name in ['shape_daily_gate_1','mid_mq_balanced075_bias025']:
    cfg=cfgs[name];steps=(100,250,500)
    if name.startswith('mid'):cfg=dataclasses.replace(cfg,name='r2_'+name);steps=(100,250,500,1000)
    pure.train(cfg,1728,steps,'recovery_repeat_probe')
    p=np.load(RUN/f'recovery_repeat_probe/{cfg.name}/s42/1728/prediction{steps[-1]}.npy')
    old=np.load(RUN/f'recovered_final/{cfg.name}/s42/1728/prediction{steps[-1]}.npy')
    rows.append(dict(name=name,same_config_same_seed=True,bit_equal=bool(np.array_equal(p,old)),
        max_absolute=float(abs(p-old).max()),mean_relative=float((abs(p-old)/np.maximum(old,1)).mean())))
write(OUT/'recovery/repeatability_probe.json',rows);print('REPEATABILITY',rows,flush=True)
