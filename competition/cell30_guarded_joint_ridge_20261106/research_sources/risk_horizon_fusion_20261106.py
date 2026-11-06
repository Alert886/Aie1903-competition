"""Forecast-flow gated short bridge and learned long-range expert fusion."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
BASE=Path('/ai/aie1903')
sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
from round33_protocol import metrics,METRICS
BRIDGE=BASE/'work/cell30_horizon_bridge_20261106_v2'
OUT=BASE/'work/cell30_risk_horizon_fusion_20261106_v1'
SPECS={f'{parent}_{gate}_tau{tau}':dict(parent=parent,gate=gate,tau=tau)
 for parent in ['anchor','learned_mae'] for gate in ['protect300k','protect1m'] for tau in [3,6,12]}

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),specs=SPECS,primary=PRIMARY,
       formula='parent + exp(-(h+1)/tau)*predicted_flow_gate*(Ridge-parent)',
       gates=dict(protect300k='clip((parent-300000)/700000,0,1)',protect1m='clip((parent-1000000)/1000000,0,1)'),
       learned_parent='Previously fitted full_mae04, trained only completed past forecasts; all existing coefficients frozen',
       hypothesis='Global short bridge improved RMSE and 1M but damaged low-flow percentage errors; preserve those predictions using gates based ONLY on forecast values',
       selection='Completed primary forecasts only, require five historical pooled metrics all improve, otherwise anchor',
       post_exploration_research=True,history_previously_explored=True,independent_hidden_test=False,automatic_submission=False))
    data=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv');y=data.iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    parents=dict(anchor=anchors,learned_mae={o:np.load(PREV/f'predictions/{o}/full_mae04.npy') for o in ORIGINS})
    preds={name:{} for name in SPECS}
    for o in ORIGINS:
        ridge=np.load(BRIDGE/f'experts/{o}/ridge.npy')
        for name,v in SPECS.items():
            p=parents[v['parent']][o]
            gate=np.clip((p-(3e5 if v['gate']=='protect300k' else 1e6))/(7e5 if v['gate']=='protect300k' else 1e6),0,1)
            w=np.exp(-(np.arange(H)+1)/v['tau'])[:,None]*gate
            preds[name][o]=np.maximum(p+w*(ridge-p),1)
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,preds[name][o])
    selected={};selection=[]
    for o in ORIGINS:
        prior=[s for s in PRIMARY if s+H<=o];eligible=[]
        if prior:
            truth=np.concatenate([y[s:s+H] for s in prior]);bs=metrics(truth,np.concatenate([anchors[s] for s in prior]))
            for name in SPECS:
                ratios=metrics(truth,np.concatenate([preds[name][s] for s in prior]))/bs
                if (ratios<1).all():eligible.append((float(ratios.mean()),name))
        chosen=min(eligible)[1] if eligible else 'anchor';selected[o]=preds[chosen][o] if chosen!='anchor' else anchors[o]
        selection.append(dict(origin=o,chosen=chosen,completed_primary=prior))
    rows=[dict(model=name,**score(y,p,anchors)) for name,p in preds.items()]
    selector=dict(model='causal_selected',**score(y,selected,anchors))
    for name,p in {**preds,'causal_selected':selected}.items():
        table=template.copy();table.iloc[:,1:]=p[1728]
        path=OUT/f'submissions/CELL30_RISK_BRIDGE_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,selector=selector,selection=selection,
        gate_passed=[r['model'] for r in rows+[selector] if r['comprehensive_gate_passed']],
        post_exploration_research=True,history_previously_explored=True,independent_hidden_test=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=[dict(model=r['model'],gains=r['gains_pct'],wins=r['dual_absolute_winning_windows']) for r in rows+[selector]]),ensure_ascii=False))
if __name__=='__main__':main()
