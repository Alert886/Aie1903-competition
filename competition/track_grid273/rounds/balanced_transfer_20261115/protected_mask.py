import json
import numpy as np
from common import P,EVAL,load,summarize
ARMS=['protected_mask100k','expanded_protected_mask100k','expanded_protected_mask10k']


def correction(o,native,b,threshold):
    confidence=np.maximum(2*native[f'p{threshold}_{o}']-1,0)**2
    protection=np.maximum(1-(b/1e6)**2,0)**2
    d=np.clip(confidence*protection*(native[f'b{threshold}_{o}']-b),-.025*b,.025*b)
    assert np.all(d[b>=1e6]==0)
    return d


def main():
    _,y,team,native,balanced=load();expanded=np.load(P/'segmented_predictions.npz');preds={}
    for o in EVAL+[1728]:
        b=balanced[f'p_{o}'];d=correction(o,native,b,100000);e=expanded[f'expanded_capacity_pooled_{o}']
        preds[f'protected_mask100k_{o}']=b+d;preds[f'expanded_protected_mask100k_{o}']=e+d
        preds[f'expanded_protected_mask10k_{o}']=e+correction(o,native,b,10000)
    result={'plan':json.loads((P/'protected_mask_plan.json').read_text()),'candidates':summarize(preds,y,team,balanced,ARMS)}
    np.savez_compressed(P/'protected_mask_predictions.npz',**preds);(P/'protected_mask_results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
