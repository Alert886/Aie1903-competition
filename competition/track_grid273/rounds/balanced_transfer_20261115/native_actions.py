import json
import numpy as np
from common import P,OS,EVAL,load,summarize
ARMS=['native_pareto_interval','confident_mask100k','confident_mask10k']


def actions(o,native,b):
    points=np.stack([native[f'{k}_{o}'] for k in ['q50','mean','b1','b10000','b100000']]);lo=points.min(0);hi=points.max(0)
    out={'native_pareto_interval':np.clip(b,lo,hi)}
    for name,t in [('confident_mask100k',100000),('confident_mask10k',10000)]:
        gate=np.maximum(2*native[f'p{t}_{o}']-1,0)**2
        out[name]=b+gate*(native[f'b{t}_{o}']-b)
    return {k:b+np.clip(v-b,-.025*b,.025*b) for k,v in out.items()}


def main():
    _,y,team,native,balanced=load();preds={}
    for o in EVAL+[1728]:
        for k,v in actions(o,native,balanced[f'p_{o}']).items():preds[f'{k}_{o}']=v
    result={'plan':json.loads((P/'native_actions_plan.json').read_text()),'candidates':summarize(preds,y,team,balanced,ARMS)}
    np.savez_compressed(P/'native_actions_predictions.npz',**preds);(P/'native_actions_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
