"""Seal Sunday labels locally; supply weekdays only to new training/inference jobs."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,data,write,sha

OUT=ROOT.parent/'round41_cell30_sunday_holdout_20261103'


def prepare(table):
    ts=pd.to_datetime(table.iloc[:,0]);week=table.loc[ts.dt.dayofweek<5].copy().reset_index(drop=True)
    sunday=table.loc[ts.dt.dayofweek==6].copy().reset_index(drop=True)
    assert len(week)==1438 and len(sunday)==288
    # Only input placeholders for the unobserved last two Friday clock points.
    # They NEVER become training labels. No Sunday values enter this operation.
    wt=pd.to_datetime(week.iloc[:,0]);minute=wt.dt.hour*60+wt.dt.minute
    bridge=[]
    for clock in [1430,1435]:
        observed=week.loc[minute==clock].iloc[:,1:].to_numpy(dtype=float)
        assert len(observed)==4
        bridge.append([str(wt.iloc[-1].normalize()+pd.Timedelta(minutes=clock)),*observed.mean(0)])
    inputs=pd.concat([week,pd.DataFrame(bridge,columns=week.columns)],ignore_index=True)
    assert len(inputs)==1440
    return week,sunday,inputs


def main():
    OUT.mkdir(exist_ok=True);_,table,_=data();week,sunday,inputs=prepare(table)
    week.to_csv(OUT/'weekday_train.csv',index=False);sunday.to_csv(OUT/'sunday_validation_ONLY.csv',index=False)
    inputs.to_csv(OUT/'weekday_inference_input.csv',index=False)
    changed=table.copy();mask=pd.to_datetime(table.iloc[:,0]).dt.dayofweek==6
    changed.loc[mask,table.columns[1:]]=1e12
    a,_,b=prepare(changed);pd.testing.assert_frame_equal(week,a);pd.testing.assert_frame_equal(inputs,b)
    write(OUT/'plan.json',dict(mode='reverse-day holdout transfer experiment, not chronological future forecasting',
        training_dates=['2024-12-02','2024-12-06'],training_real_rows=1438,
        validation_date='2024-12-01',validation_rows=288,validation_source_sha256=sha(OUT/'sunday_validation_ONLY.csv'),
        validation_not_uploaded_to_training_server=True,weekday_inputs_invariant_to_sunday_mutation=True,
        inference_bridge='last two Friday slots unavailable: weekday same-clock mean, input only, excluded from all training targets',
        intermediate_origins=[576,865],final_training_cutoff=1438,final_inference_origin=1440,horizon=289,
        scoring='first 288 forecast slots correspond by clock to full Sunday; drop step289',
        experts='weekday seasonal/clock mean, Fourier, fresh simple LSTM, legacy multiscale LSTM, available pinned foundation experts',
        comparisons='standalone experts, rebuilt fusion-method baselines, R36-style gate, R38-style calibrations',
        fidelity='R36/R30 original submitted weights and forecasts excluded; full legacy chain may be unavailable; label structural controls explicitly',
        training='weekdays only; seeds42/1903; fixed 2000 simple-LSTM steps and 600 legacy-LSTM steps; no Sunday early stopping',
        gate_training='complete disjoint weekday origin windows only, excluded destination cell groups',
        selection='all recipes frozen before reading Sunday scores; no automatic portal submission',
        design_history_already_exposed=True,automatic_submission=False))
    print('PREPARED',week.shape,sunday.shape,inputs.shape)


if __name__=='__main__':main()
