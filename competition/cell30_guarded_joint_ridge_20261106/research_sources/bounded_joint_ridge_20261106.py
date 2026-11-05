"""Amplitude and direction guards for complementary peak corrections."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
CROSS=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
EXT=BASE/'work/cell30_external_fusion_replay_v1/experiment_v1'
LORA=BASE/'work/cell30_chronos_lora_v1'
OUT=BASE/'work/cell30_bounded_joint_ridge_20261106_v1'
SPECS={f'{mode}_{cross_guard}_{ridge_policy}':dict(mode=mode,cross_guard=cross_guard,ridge_policy=ridge_policy)
       for mode in ['joint_cells','joint_with_total'] for cross_guard in ['plain','protect_downward_peak'] for ridge_policy in ['bounded','upward_only','downward_only']}

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),specs=SPECS,primary=PRIMARY,
      formula='b+0.125*guard*clip(joint_adapted_median-frozen_independent_median,+/-0.1*b)+0.5*clip(0.05*flowgate*(Ridge-b),+/-0.02*b)',
      guards='Optional suppress negative Chronos innovation above predicted600k..1.2M. Ridge symmetric, upward-only or downward-only bounded correction.',
      selection='Exploratory policies evaluated on previously explored development windows; no independent hidden test',
      history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchor={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS};r83={o:np.load(PREV/f'features/{o}/r83.npy') for o in ORIGINS}
    pred={name:{} for name in SPECS}
    for o in ORIGINS:
        b=anchor[o];frozen=np.load(OLD/f'round48_cell30_causal_state_20261104/gpu/foundation/chronos/raw/{o}/quantiles.npy')[4]
        ridge=np.load(EXT/f'expert_predictions/{o}/ridge.npy');flow=np.clip((b-6e5)/6e5,0,1)
        for name,v in SPECS.items():
            mode=v['mode']
            q=np.load(CROSS/f'quantiles/{o}/{mode}/frozen/quantiles.npy')[4] if o==336 else np.mean([np.load(CROSS/f'quantiles/{o}/{mode}/adapted_s{seed}/quantiles.npy')[4] for seed in [42,1903]],axis=0)
            delta=.125*np.clip(q-frozen,-.1*b,.1*b)
            if v['cross_guard']=='protect_downward_peak':delta*=np.where(delta<0,1-flow,1)
            lower=0 if v['ridge_policy']=='upward_only' else -.02*b
            upper=0 if v['ridge_policy']=='downward_only' else .02*b
            rd=.5*np.clip(.05*flow*(ridge-b),lower,upper)
            p=np.maximum(b+delta+rd,1);pred[name][o]=p
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
    rows=[]
    for name,p in pred.items():
        row=dict(model=name,vs_lora=score(y,p,anchor),vs_r83=score(y,p,r83))
        row['gate_passed']=bool(row['vs_lora']['comprehensive_gate_passed'] and row['vs_r83']['all_five_improved']);rows.append(row)
        table=template.copy();table.iloc[:,1:]=p[1728];path=OUT/f'submissions/CELL30_BOUNDED_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,specs=SPECS,gate_passed=[r['model'] for r in rows if r['gate_passed']],
      history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    write(OUT/'evaluation.json',result)
    print(json.dumps(dict(gate_passed=result['gate_passed'],rows=[dict(model=r['model'],gains=r['vs_lora']['gains_pct'],wins=r['vs_lora']['dual_absolute_winning_windows'],all_five=r['vs_lora']['all_five_improved']) for r in rows]),ensure_ascii=False))
if __name__=='__main__':main()
