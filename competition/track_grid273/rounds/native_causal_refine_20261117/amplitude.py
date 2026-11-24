import json
import numpy as np
from refine import P,OS,H,load,score,directions

def main():
    y,base,native,pack,ch=load();source=np.load(P/'warmup_predictions.npz');fits=json.loads((P/'frozen_fits.json').read_text())
    cfg=json.loads((P/'AMPLITUDE_PLAN.json').read_text());out={};pred={}
    yy=np.concatenate([y[o-290:o-290+H] for o in OS[:-1]]);bb=np.concatenate([base[f'final_{o}'] for o in OS[:-1]]);reference=score(yy,bb)
    wformal=np.array(fits['extended_guarded']['1728']['deployed_weights'])
    for scale in cfg['fixed_scales']:
        name=f'scale_{scale:.1f}';rows={};bounded=True
        for o in OS:
            b=base[f'final_{o}'];p=b+scale*(source[f'warmup_extended_{o}']-b);pred[f'{name}_{o}']=p
            maximum=float(np.max(abs(p-b)/np.maximum(b,1e-12)));bounded&=maximum<=.08+1e-10
            row={'maximum_relative_correction':maximum,'cold_start':o in [861,1150]}
            if o!=1728:
                yt=y[o-290:o-290+H];m=score(yt,p);row.update({'metrics':m.tolist(),'gain_latest_pct':(100*(1-m/score(yt,b))).tolist()})
            rows[str(o)]=row
        m=score(yy,np.concatenate([pred[f'{name}_{o}'] for o in OS[:-1]]));g=100*(1-m/reference)
        in_sample=[]
        for o in OS[:-1]:
            b,d=directions(o,base,native,pack,ch);yt=y[o-290:o-290+H]
            in_sample.append((100*(1-score(yt,b+scale*(d@wformal))/score(yt,b))).tolist())
        passed=bool(bounded and (g>.0001).all() and (np.array([rows[str(o)]['gain_latest_pct'] for o in OS[:-1]])>=-1e-8).all()
                    and (np.array(rows['1439']['gain_latest_pct'])>0).all() and np.min(in_sample)>=-1e-8)
        rows['pooled']={'metrics':m.tolist(),'gain_latest_pct':g.tolist()};rows['formal_weights_past_fit_gain_pct']=in_sample
        rows['passed_gate']=passed;out[name]=rows
        print(name,json.dumps(rows),flush=True)
    eligible=[n for n,r in out.items() if r['passed_gate']]
    selected=max(eligible,key=lambda n:min(out[n]['pooled']['gain_latest_pct'])) if eligible else None
    report={'selected':selected,'results':out,'baseline_pooled':reference.tolist(),'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5'],
            'cold_start_tie_origins':[861,1150],'active_historical_evaluation_origins':[1439],
            'formal_parent':'multifamily_6origin_20261115/final_frozen_predictions.npz:final_1728',
            'official_score_estimate':None,'independent_blind_validation':False}
    (P/'amplitude_results.json').write_text(json.dumps(report,indent=2));np.savez_compressed(P/'amplitude_predictions.npz',**pred)
    print('SELECTED',selected,flush=True)

if __name__=='__main__':main()
