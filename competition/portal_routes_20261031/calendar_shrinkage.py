"""Fixed shrinkage toward a same-clock weekday/weekend seasonal profile.

There is only one complete observed weekend day. This is a sensitivity expert,
not evidence that Saturday forecasting is validated by weekday backtests.
"""
import argparse
import numpy as np
from common import *

ORIGINS=[576,720,864,1008,1152,1439]


def correction(prefix, timestamps, origin):
    assert len(prefix)==origin
    z=np.log1p(prefix)
    weekend=np.asarray(timestamps.dayofweek>=5)
    deltas=[];counts=[]
    for h in range(289):
        idx=np.arange(origin+h-288,-1,-288);idx=idx[idx<origin]
        selected=idx[weekend[idx]==weekend[origin+h]]
        n=len(selected);counts.append(n)
        # Two virtual unconditional days provide fixed prior shrinkage.
        delta=n/(n+2)*(z[selected].mean(0)-z[idx].mean(0)) if n else np.zeros(prefix.shape[1])
        deltas.append(delta)
    return np.clip(np.array(deltas),-np.log(1.5),np.log(1.5)),counts


def run(reference):
    d=Data();out=RUN/'calendar_shrinkage_20261101'/reference
    write(out/'registration.json',dict(source=sha(__file__),coefficient=.1,prior_days=2,
           log_correction_cap=float(np.log(1.5)),uses_future_calendar_only=True,exposed_history=True))
    if reference=='first' and TRACK=='cell30':
        load=lambda o:np.load(ROOT.parent/'portal_cell30_20261031/followup/runs'/f'prediction_{o}.npy')
    else:load=lambda o:np.load(RUN/'reference_recovery_20261101'/f'{reference}_{o}.npy')
    records=[];scores=[];refs=[]
    for o in [*ORIGINS,1728]:
        b=load(o);delta,counts=correction(d.values[:o],d.timestamps,o)
        p=np.maximum(np.expm1(np.log1p(b)+.1*delta),0)
        np.save(out/f'prediction_{o}.npy',p)
        records.append(dict(origin=o,date=str(d.timestamps[o]),minimum_matching_days=min(counts),maximum_matching_days=max(counts)))
        if o<1728:scores.append(evaluate(d,o,p));refs.append(evaluate(d,o,b))
    result=compare(scores,refs)
    write(out/'result.json',dict(comparison=result,records=records,qualifies_historical=qualifies(result,len(ORIGINS)),
                warning='Public history contains one Sunday but no complete Saturday; weekday historical gains do not establish hidden Saturday gains.'))
    print('CALENDAR',TRACK,reference,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',choices=['first','latest'],default='latest')
    run(p.parse_args().reference)
