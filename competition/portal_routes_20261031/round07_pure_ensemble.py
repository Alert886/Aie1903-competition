"""Pure-only diversity check; no foundation predictions enter these mixtures."""
import argparse
from common import *
from round07_state_lstm import ORIGINS
from round07_matched_lstm import OUT,STEPS

p=argparse.ArgumentParser();p.add_argument('--seeds',default='42');p.add_argument('--arms',default='control,aux');args=p.parse_args();seeds=list(map(int,args.seeds.split(',')))
d=Data();reference={o:np.load(ROOT.parent/'reference'/TRACK/'pure'/f'prediction_{o}.npy') for o in ORIGINS}
refs=[evaluate(d,o,reference[o]) for o in ORIGINS];rows=[]
for arm in args.arms.split(','):
    for step in STEPS:
        pred={o:np.mean([np.load(OUT/arm/f's{s}'/str(o)/f'prediction{step}.npy') for s in seeds],axis=0) for o in ORIGINS}
        for alpha in [.05,.1,.25]:
            ps={o:(1-alpha)*reference[o]+alpha*pred[o] for o in ORIGINS}
            comparison=compare([evaluate(d,o,ps[o]) for o in ORIGINS],refs)
            row=dict(arm=arm,step=step,alpha=alpha,seeds=seeds,comparison=comparison,qualifies=qualifies(comparison,6));rows.append(row)
            print('PURE_MIX',row,flush=True)
write(OUT/f'pure_mix_{args.seeds.replace(",","_")}.json',dict(rows=rows,baseline='Latest locally completed three-seed pure LSTM',exposed_history=True))
