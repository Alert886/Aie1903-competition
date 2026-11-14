"""Actual future cohorts are diagnostic only, never inference gates."""
import json
import numpy as np
from common import P,PREV,OS,H,EVAL,load,middle


def describe(mask,y,b,p):
    if not mask.any():return {'n':0}
    return {'n':int(mask.sum()),'mean_true':float(y[mask].mean()),'mean_parent':float(b[mask].mean()),
            'MSE_contribution':float((((p-y)**2-(b-y)**2)[mask]).sum()/y.size),
            'MAE_contribution':float(((abs(p-y)-abs(b-y))[mask]).sum()/y.size)}


def main():
    y,bank,_,anchor,raw=load();result={}
    for o in EVAL:
        yt=y[o-290:o-290+H];b=bank[f'latest_{o}'];p=anchor[f'balanced_event_calibration_{o}'];row={}
        for name,values,edges in [('actual_flow',yt,[0,3e5,1e6,3e6,np.inf]),('forecast_flow',b,[0,3e5,1e6,3e6,np.inf]),('raw_probability',raw[str(o)],[0,.03,.1,.4,1.0001])]:
            row[name]={str(lo):describe((values>=lo)&(values<hi),yt,b,p) for lo,hi in zip(edges[:-1],edges[1:])}
        for name,mask,pred in [('body',yt<3e6,raw[f'body_{o}']),('tail',yt>=3e6,raw[f'tail_prediction_{o}'])]:
            row[name]={'count':int(mask.sum()),'true_mean':float(yt[mask].mean()),'pred_mean':float(pred[mask].mean()),'conditional_rmse':float(np.sqrt(np.mean((pred[mask]-yt[mask])**2)))}
        result[str(o)]=row
    (P/'anatomy.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
