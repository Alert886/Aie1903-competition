"""Fixed equal combination, explicitly selected during historical development."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
from round33_protocol import metrics,METRICS
CROSS=BASE/'work/cell30_cross_cell_chronos_20261106_v1'
REGIME=BASE/'work/cell30_regime_meta_20261106_v1'
OUT=BASE/'work/cell30_joint_regime_equal_20261106_v1'
VARIANTS=['joint_cells','joint_with_total']

def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),variants=VARIANTS,
      primary=PRIMARY,weights=[.5,.5],
      expert_a='Cross-cell Chronos 300-step two-seed mean median, 5% blend into causal learned full_mae04',
      expert_b='flow_clock_primary_mean: nonnegative regime meta weights fitted on completed past primary forecasts only',
      model_selection='Equal weights, not optimized; pair selected after inspecting previous historical experiments. These windows are DEVELOPMENT data, not an independent holdout.',
      promotion='All five pooled metrics improve vs previous LoRA AND original R83; at least2 primary windows improve MAE and RMSE together versus LoRA',
      official_score_available=False,post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchors={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS}
    r83={o:np.load(PREV/f'features/{o}/r83.npy') for o in ORIGINS}
    rows=[]
    for variant in VARIANTS:
        pred={}
        for o in ORIGINS:
            a=np.load(CROSS/f'predictions/{o}/{variant}_learned_blend05.npy')
            b=np.load(REGIME/f'predictions/{o}/flow_clock_primary_mean.npy')
            p=.5*a+.5*b;pred[o]=p
            path=OUT/f'predictions/{o}/{variant}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
        row=dict(model=variant,vs_lora=score(y,pred,anchors),vs_r83=score(y,pred,r83))
        row['gate_passed']=bool(row['vs_lora']['comprehensive_gate_passed'] and row['vs_r83']['all_five_improved'])
        rows.append(row)
        table=template.copy();table.iloc[:,1:]=pred[1728]
        path=OUT/f'submissions/CELL30_JOINT_REGIME_EQUAL_{variant}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
        check=pd.read_csv(path)
        assert check.shape==(289,31) and list(check)==list(template) and check.iloc[:,0].equals(template.iloc[:,0])
        assert np.isfinite(check.iloc[:,1:]).all().all() and (check.iloc[:,1:]>=1).all().all()
    result=dict(status='complete',variants=rows,gate_passed=[r['model'] for r in rows if r['gate_passed']],
      post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    write(OUT/'evaluation.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
