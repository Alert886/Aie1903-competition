"""Soft, correlation-weighted reconciliation between related independent sensors.

Uses the provided membership only. Grid sums are NOT forced to equal Cell values.
Relations are estimated from past actuals; future inputs are model predictions.
"""
import numpy as np
import pandas as pd
from common import *

ORIGINS=[576,720,864,1008,1152,1439,1728]
OUT=RUN/'cross_track_shrinkage_20261101'


def adjustment(x,y,future_x,current_y):
    x=np.log1p(x);y=np.log1p(y)
    xc=x-x.mean();yc=y-y.mean()
    variance_x=np.mean(xc**2);variance_y=np.mean(yc**2);cov=np.mean(xc*yc)
    rho=float(np.clip(cov/np.sqrt(max(variance_x*variance_y,1e-20)),0,1))
    # Prior slope 1, ridge in log-variance units; no per-fold hyperparameter fit.
    beta=float(np.clip((cov+.1)/(variance_x+.1),.5,1.5))
    conditional=y.mean()+beta*(np.log1p(future_x)-x.mean())
    delta=.1*rho**2*np.clip(conditional-np.log1p(current_y),-np.log(1.5),np.log(1.5))
    return delta,dict(correlation=rho,slope=beta)


def main():
    cells=Data('cell30');grids=Data('grid273')
    assert cells.timestamps.equals(grids.timestamps)
    membership=pd.read_csv(ROOT/'data/grid273/grid_cell_membership.csv')
    assert membership.grid_id.is_unique and set(membership.grid_id)==set(grids.columns)
    assert set(membership.cell_id)==set(cells.columns)
    registry=dict(alpha=.1,correlation_power=2,ridge=.1,slope_bounds=[.5,1.5],
          log_change_cap=float(np.log(1.5)),exact_sum_constraint=False,
          sources={p.name:sha(p) for p in [ROOT/'cross_track_shrinkage.py',ROOT/'data/grid273/grid_cell_membership.csv']},
          exposed_history=True,role='fusion branch; cross-track predictions never enter pure LSTM training')
    path=OUT/'registration.json'
    if path.exists():assert read(path)==registry
    else:write(path,registry)
    result_scores=[];refs=[];records=[]
    for o in ORIGINS:
        cell_pred=np.load(ROOT/f'runs/cell30/reference_recovery_20261101/latest_{o}.npy')
        grid_pred=np.load(ROOT/f'runs/grid273/reference_recovery_20261101/latest_{o}.npy')
        base=cell_pred if TRACK=='cell30' else grid_pred
        result=base.copy();record=[]
        for cell_id,group in membership.groupby('cell_id',sort=False):
            ci=cells.columns.index(cell_id);ix=[grids.columns.index(g) for g in group.grid_id]
            cell_history=cells.values[:o,ci]
            grid_history=grids.values[:o,ix].sum(1)
            group_pred=grid_pred[:,ix].sum(1)
            if TRACK=='cell30':
                delta,meta=adjustment(grid_history,cell_history,group_pred,cell_pred[:,ci])
                result[:,ci]=np.maximum(np.expm1(np.log1p(base[:,ci])+delta),0)
            else:
                delta,meta=adjustment(cell_history,grid_history,cell_pred[:,ci],group_pred)
                result[:,ix]=base[:,ix]*np.exp(delta[:,None])
            record.append(dict(cell=cell_id,**meta))
        np.save(OUT/f'prediction_{o}.npy',result)
        records.append(dict(origin=o,relations=record,last_fit_label=o-1))
        if o<1728:
            result_scores.append(evaluate(cells if TRACK=='cell30' else grids,o,result))
            refs.append(evaluate(cells if TRACK=='cell30' else grids,o,base))
    comparison=compare(result_scores,refs)
    reproduced=read(RUN/'reference_recovery_20261101/result.json')['latest_csv_replay']['close']
    accepted=qualifies(comparison,6) and reproduced
    report=dict(comparison=comparison,records=records,reference_reproduced=reproduced,
         qualifies_vs_rebuilt=qualifies(comparison,6),qualifies_historical=accepted,
         goal_1pct=accepted and comparison['gain_percent']>=1,
         warning='Cell and Grid are independently measured; this is a soft learned relationship. Historical validation has already been exposed.')
    write(OUT/'result.json',report)
    if accepted:csv(cells if TRACK=='cell30' else grids,result,OUT/f'{TRACK}_cross_track_candidate.csv')
    print('CROSS_TRACK',TRACK,comparison,'ACCEPTED',accepted,flush=True)


if __name__=='__main__':main()
