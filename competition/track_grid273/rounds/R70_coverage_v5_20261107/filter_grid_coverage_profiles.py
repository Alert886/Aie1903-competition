"""Apply the declared risk budget using a previously explored validation window.

This is validation-based selection, explicitly not an independent final test.
"""
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import NAMES,sha,write
from r70_joint_guards_gpu import directions
from evaluate_grid_hazard_peak import build_options,scored

def main():
    p=argparse.ArgumentParser()
    for n in ('data','reference','training','source','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();f=json.loads((a.source/'frozen_selection.json').read_text())
    config=json.loads((a.source/'coverage_selection_config.json').read_text());c=config['criteria']
    b=np.load(a.reference/'prediction_1439.npy',allow_pickle=False)
    y=pd.read_csv(a.data/'grid_train.csv').iloc[1439:1728,1:].to_numpy(float)
    pool,audit=build_options(a.training,1439,b);x=directions(b,b,{n:pool[n] for n in f['options']})
    rows=[];predictions={}
    for row in f['profiles']:
        pred=np.maximum(b+(f['damping']*x@np.array(row['weights'])).reshape(b.shape),1.)
        score=scored(y,pred,b);g=score['gains_pct']
        ok=bool(row['eligible'] and score['mean_gain_pct']>=c['min_mean_gain_pct'] and
            min(g[k] for k in NAMES[:2])>=-c['max_mae_rmse_increase_pct'] and
            min(g[k] for k in NAMES[3:])>=-c['max_masked_increase_pct'])
        rows.append(dict(profile=row['profile'],accepted=ok,score=score,development_worst_gain=row['worst_window']))
        predictions[row['profile']]=pred
    eligible=[r for r in rows if r['accepted']]
    chosen=max(eligible,key=lambda r:r['development_worst_gain'],default=None)
    a.output.mkdir(parents=True)
    shutil.copyfile(a.source/'plan.json',a.output/'plan.json')
    shutil.copyfile(a.source/'coverage_selection_config.json',a.output/'coverage_selection_config.json')
    original=f['selected']
    f['selected']=next((r for r in f['profiles'] if chosen and r['profile']==chosen['profile']),None)
    f['validation_selection_note']='Candidates ranked by development worst-window gain; rejected by risk caps on previously explored 1439. No independent final test.'
    write(a.output/'frozen_selection.json',f)
    if chosen:
        np.save(a.output/'prediction_1439.npy',predictions[chosen['profile']])
        write(a.output/'retrospective.json',dict(eligible=True,score=chosen['score'],training_audit=audit,used_for_safety_selection=True))
    write(a.output/'safety_filter.json',dict(source_selection_sha256=sha(a.source/'frozen_selection.json'),
       original_selected=original['profile'] if original else None,selected=chosen['profile'] if chosen else None,
       profiles=rows,criteria=c,validation_previously_explored=True,validation_used_for_selection=True,
       source_sha256=sha(Path(__file__))))
    print(json.dumps(dict(selected=chosen,profiles=rows),default=float),flush=True)
if __name__=='__main__':main()
