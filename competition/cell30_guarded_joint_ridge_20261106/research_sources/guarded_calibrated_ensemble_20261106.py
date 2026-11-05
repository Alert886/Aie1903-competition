"""Conservative 9:1 guarded-core and previously trained calibration ensemble."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
BASE=Path('/ai/aie1903');sys.path.insert(0,str(BASE/'incoming'))
from train_temporal_fusion_20261106 import OLD,PREV,score,write,sha,ORIGINS,PRIMARY,H
GUARD=BASE/'work/cell30_bounded_joint_ridge_20261106_v1'
TEMP=BASE/'work/cell30_temporal_fusion_20261106_v1'
OUT=BASE/'work/cell30_guarded_calibrated_20261106_v2'
SPECS={f'{mode}_{calibration}':dict(mode=mode,calibration=calibration) for mode in ['joint_cells','joint_with_total'] for calibration in ['temporal_minimax','learned_mae']}
def main():
    assert not (OUT/'plan.json').exists()
    write(OUT/'plan.json',dict(source_sha256=sha(__file__),specs=SPECS,weights=[.9,.1],primary=PRIMARY,
       guarded_core='Cross-cell adapted innovation with negative peak guard, plus symmetric bounded external Ridge correction',
       calibration='Previously trained temporal minimax or full_mae04; fit all coefficients on completed past blocks only; no new true-flow gate',
       selection='Conservative9:1 shrinkage after3:1 failed window stability, during iterative DEVELOPMENT; all recipes and failed cases retained; these are not fresh holdout scores',
       history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,automatic_submission=False))
    y=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_train.csv').iloc[:,1:].to_numpy(float)
    template=pd.read_csv(OLD/'portal_routes_20261031/data/cell30/cell_30_test.csv')
    anchor={o:np.load(PREV/f'features/{o}/anchor.npy') for o in ORIGINS};r83={o:np.load(PREV/f'features/{o}/r83.npy') for o in ORIGINS}
    rows=[]
    for name,v in SPECS.items():
        pred={}
        for o in ORIGINS:
            core=np.load(GUARD/f'predictions/{o}/{v["mode"]}_protect_downward_peak_bounded.npy')
            cal=np.load(TEMP/f'predictions/{o}/full_shared_minimax.npy') if v['calibration']=='temporal_minimax' else np.load(PREV/f'predictions/{o}/full_mae04.npy')
            p=.9*core+.1*cal;pred[o]=p
            path=OUT/f'predictions/{o}/{name}.npy';path.parent.mkdir(parents=True,exist_ok=True);np.save(path,p)
        row=dict(model=name,vs_lora=score(y,pred,anchor),vs_r83=score(y,pred,r83))
        row['gate_passed']=bool(row['vs_lora']['comprehensive_gate_passed'] and row['vs_r83']['all_five_improved']);rows.append(row)
        table=template.copy();table.iloc[:,1:]=pred[1728];path=OUT/f'submissions/CELL30_GUARDED_{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);table.to_csv(path,index=False,float_format='%.10f')
    result=dict(status='complete',variants=rows,specs=SPECS,gate_passed=[r['model'] for r in rows if r['gate_passed']],
       history_previously_explored=True,post_selection_development=True,independent_hidden_test=False,official_score_available=False,automatic_submission=False)
    write(OUT/'evaluation.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
