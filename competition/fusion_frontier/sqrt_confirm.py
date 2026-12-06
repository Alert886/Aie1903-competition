"""Replay the frozen sqrt-LSTM recipe into a separate directory."""
import argparse
from common import *
sys.path.insert(0,str(ROBUST))
import step_experiment as old
from research.model import Config
old.OUT=ROOT/'runs/sqrt_confirmation'
p=argparse.ArgumentParser();p.add_argument('--origins',nargs='+',type=int,default=DEV);p.add_argument('--seeds',nargs='+',type=int,default=[1903,2026]);a=p.parse_args()
cfg=next(c for c in old.get_configs() if c.name=='sqrt_q40')
with Budget(BASE/'runs/main/budget.json','stability') as budget:
    for seed in a.seeds:
        for origin in a.origins:
            old.train_steps(Data(),Config(**{**cfg.to_dict(),'seed':seed}),origin,[600],budget)
print('SQRT_CONFIRM_COMPLETE',flush=True)
