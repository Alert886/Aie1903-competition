import json
import numpy as np
from refine import P,OS,H,load,directions,fit,score

def main():
    y,base,native,pack,ch=load();bank={o:directions(o,base,native,pack,ch) for o in OS}
    plan=json.loads((P/'BUDGET_PLAN.json').read_text());pred={};fits={}
    for config in plan['arms']:
        n=config['id'];fits[n]={}
        for o in OS:
            if sum(s+H<=o for s in OS)<2:
                w=np.zeros(8);meta={'cold_start':True,'weights':w.tolist(),'max_target':None}
            else:w,meta=fit(o,y,base,bank,config)
            b,d=bank[o];p=b+d@w;fits[n][str(o)]=meta;pred[f'{n}_{o}']=p
            print('BUDGET',n,o,json.dumps(meta),flush=True)
    (P/'budget_frozen_fits.json').write_text(json.dumps(fits,indent=2))
    yy=np.concatenate([y[o-290:o-290+H] for o in OS[:-1]]);bb=np.concatenate([base[f'final_{o}'] for o in OS[:-1]]);ref=score(yy,bb)
    out={}
    for cfg in plan['arms']:
        n=cfg['id'];rows={};valid=True
        for o in OS:
            b=base[f'final_{o}'];p=pred[f'{n}_{o}'];maxdelta=float(np.max(abs(p-b)/np.maximum(b,1e-12)))
            valid&=np.isfinite(p).all() and (p>=0).all() and maxdelta<=.08
            row={'max_relative_correction':maxdelta,'cold_start':o in [861,1150]}
            if o!=1728:
                yt=y[o-290:o-290+H];m=score(yt,p);row.update({'metrics':m.tolist(),'gain_latest_pct':(100*(1-m/score(yt,b))).tolist()})
            rows[str(o)]=row
        m=score(yy,np.concatenate([pred[f'{n}_{o}'] for o in OS[:-1]]));g=100*(1-m/ref)
        valid=bool(valid and (g>.0001).all() and (np.array([rows[str(o)]['gain_latest_pct'] for o in OS[:-1]])>=-1e-8).all() and (np.array(rows['1439']['gain_latest_pct'])>0).all())
        rows['pooled']={'metrics':m.tolist(),'gain_latest_pct':g.tolist()};rows['passed_gate']=valid;out[n]=rows
        print('RESULT',n,json.dumps(rows),flush=True)
    np.savez_compressed(P/'budget_predictions.npz',**pred)
    (P/'budget_results.json').write_text(json.dumps({'results':out,'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5']},indent=2))

if __name__=='__main__':main()
