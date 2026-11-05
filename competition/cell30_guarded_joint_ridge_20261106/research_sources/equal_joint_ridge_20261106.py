"""Equal combination of new cross-cell innovation and external peak Ridge."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
from round33_protocol import METRICS
CROSS=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
EXT=BASE/'work/cell30_external_fusion_replay_v1/experiment_v1'
OUT=BASE/'work/cell30_joint_ridge_equal_20261106_v1'

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),variants=['joint_cells','joint_with_total'],primary=PRIMARY,
      expert_a='b+0.25*clip(new cross-cell adapted median - old independent frozen median, +/-0.1*b)',
      expert_b='b+0.05*clip((b-600000)/600000,0,1)*(external Ridge-b)',weights=[.5,.5],
      selection='Fixed equal pair selected during iterative historical development; no independent holdout or official improvement claimed',
      promotion='All five pooled metrics improve vs previous LoRA and R83, MAE/RMSE jointly improve in >=2/3 windows vsLoRA',
      history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS};r83={o:np.load(PREV/f'features/{o}/r83.npy') for o in ORIGINS}
    rows=[]
    for mode in ['joint_cells','joint_with_total']:
        pred={}
        for o in ORIGINS:
            b=anchors[o];a=np.load(CROSS/f'predictions/{o}/{mode}_anchor_delta_frozen25.npy')
            ridge=np.load(EXT/f'expert_predictions/{o}/ridge.npy');g=np.clip((b-6e5)/6e5,0,1)
            r=np.maximum(b+.05*g*(ridge-b),1);pred[o]=.5*a+.5*r
            path=OUT/f'predictions/{o}/{mode}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,pred[o])
        row=dict(model=mode,vs_lora=score(y,pred,anchors),vs_r83=score(y,pred,r83))
        row['gate_passed']=bool(row['vs_lora']['comprehensive_gate_passed'] and row['vs_r83']['all_five_improved']);rows.append(row)
        table=template.copy();table.iloc[:,1:]=pred[1728]
        target=OUT/f'submissions/CELL30_JOINT_RIDGE_EQUAL_{mode}.csv';target.parent.mkdir(parents=True,exist_ok=True);table.to_csv(target,index=False,float_format='%.10f')
        check=pd.read_csv(target);assert check.shape==(289,31) and check.iloc[:,0].equals(template.iloc[:,0]) and list(check)==list(template)
        assert np.isfinite(check.iloc[:,1:]).all().all() and (check.iloc[:,1:]>=1).all().all()
    result=dict(status='complete',variants=rows,gate_passed=[r['model'] for r in rows if r['gate_passed']],history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    write(OUT/'evaluation.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
