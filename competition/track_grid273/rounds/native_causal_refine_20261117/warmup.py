import json
import numpy as np
from refine import P,OS,H,load,score

def compose(o,base,native,core,head,tiny=False):
    prior=[s for s in OS if s+H<=o]
    if len(prior)<2 or len(prior)*H<576:return base[f'final_{o}'].copy(),{'active':False,'closed_days':len(prior)}
    b=base[f'final_{o}'];p=core[f'extended_guarded_{o}'].copy()
    if tiny:
        gate=np.maximum(1-b/10000,0)**2*np.maximum(1-native[f'p10000_{o}']/.08,0)**2
        p+=gate*np.minimum(head[f'equal5_s0.25_{o}']-b,0)
    return p,{'active':True,'closed_days':len(prior),'max_training_target':max(prior)+H-1}

def main():
    y,base,native,pack,ch=load();core=np.load(P/'predictions.npz');head=np.load(P/'head_predictions.npz')
    pred={};metadata={};arms=['warmup_extended','warmup_extended_tiny_head']
    for name in arms:
        metadata[name]={}
        for o in OS:
            p,m=compose(o,base,native,core,head,tiny=name.endswith('tiny_head'));pred[f'{name}_{o}']=p;metadata[name][str(o)]=m
            assert np.isfinite(p).all() and (p>=0).all()
    (P/'warmup_frozen.json').write_text(json.dumps({'rule':json.loads((P/'WARMUP_PLAN.json').read_text()),'activation':metadata},indent=2))
    yy=np.concatenate([y[o-290:o-290+H] for o in OS[:-1]]);bb=np.concatenate([base[f'final_{o}'] for o in OS[:-1]])
    baseline=score(yy,bb);out={}
    for name in arms:
        wins={}
        for o in OS[:-1]:
            yt=y[o-290:o-290+H];m=score(yt,pred[f'{name}_{o}']);b=score(yt,base[f'final_{o}'])
            wins[str(o)]={'metrics':m.tolist(),'gain_latest_pct':(100*(1-m/b)).tolist(),'correction_active':metadata[name][str(o)]['active']}
        m=score(yy,np.concatenate([pred[f'{name}_{o}'] for o in OS[:-1]]));g=100*(1-m/baseline)
        passed=bool((g>.0001).all() and (np.array([r['gain_latest_pct'] for r in wins.values()])>=-1e-8).all() and (np.array(wins['1439']['gain_latest_pct'])>0).all())
        wins['pooled']={'metrics':m.tolist(),'gain_latest_pct':g.tolist()};wins['passed_gate']=passed;out[name]=wins
        print(name,json.dumps(wins),flush=True)
    eligible=[n for n,r in out.items() if r['passed_gate']]
    selected=max(eligible,key=lambda n:min(out[n]['pooled']['gain_latest_pct'])) if eligible else None
    report={'selected':selected,'baseline_pooled':baseline.tolist(),'results':out,'metric_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5'],
            'active_historical_evaluation_origins':[1439],'cold_start_tie_origins':[861,1150],
            'independent_blind_validation':False,'official_performance_measured':False,'all5_historical_pooled_improved':selected is not None}
    (P/'warmup_results.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(P/'warmup_predictions.npz',**pred)
    print('SELECTED',selected,flush=True)

if __name__=='__main__':main()
