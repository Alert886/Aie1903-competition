"""Locate remaining errors; truth-defined bands are diagnostics, never routers."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiment import HORIZON,NAMES,metrics,write
from r70_joint_guards_gpu import directions
from evaluate_grid_lora_v2 import bank

def main():
    p=argparse.ArgumentParser()
    for name in ('data','reference','grouped','univariate','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    table=pd.read_csv(args.data/'grid_train.csv')
    y_all=table.iloc[:,1:].to_numpy(float)
    frozen=json.loads((args.output/'frozen_selection.json').read_text())
    report={}
    for o in (861,1150,1439):
        y=y_all[o:o+HORIZON]
        base=np.load(args.reference/f'prediction_{o}.npy',allow_pickle=False)
        candidates,_=bank(args,o,base)
        candidates={n:candidates[n] for n in frozen['options']}
        v3=np.maximum(base+(frozen['damping']*directions(base,base,candidates)@np.array(frozen['selected']['weights'])).reshape(base.shape),1.)
        err=abs(v3-y)
        rel=np.where(y>0,err/np.maximum(y,1.),0.)
        # The official denominator is y for all positive y, including y<1.
        rel=np.divide(err,y,out=np.zeros_like(err),where=y>0)
        bins=[]
        boundaries=[0.,1.,10.,100.,1000.,10000.,100000.,1e6,np.inf]
        for lo,hi in zip(boundaries[:-1],boundaries[1:]):
            m=(y>lo)&(y<=hi)
            if not m.any():
                continue
            bins.append(dict(true_range=[lo,None if np.isinf(hi) else hi],n=int(m.sum()),
                mae_share_pct=float(100*err[m].sum()/err.sum()),
                squared_error_share_pct=float(100*np.square(err[m]).sum()/np.square(err).sum()),
                mape_share_pct=float(100*rel[m].sum()/rel.sum()),
                median_truth=float(np.median(y[m])),median_prediction=float(np.median(v3[m])),
                mape_v3=float(100*rel[m].mean()),
                mape_v2=float(100*(abs(base[m]-y[m])/y[m]).mean())))
        n=max(1,int(.01*err.size))
        biggest=np.sort(np.square(err).ravel())[-n:]
        leads=[]
        for start,end in ((0,72),(72,144),(144,216),(216,289)):
            a,b=metrics(y[start:end],v3[start:end]),metrics(y[start:end],base[start:end])
            leads.append(dict(range=[start,end],v3=dict(zip(NAMES,a)),gains_pct=dict(zip(NAMES,100*(1-a/b)))))
        report[str(o)]=dict(metrics_v3=dict(zip(NAMES,metrics(y,v3))),
            true_band_diagnostic_only=bins,top_one_percent_mse_share_pct=float(100*biggest.sum()/np.square(err).sum()),
            leads=leads,actual_zero_count=int((y==0).sum()),
            small_prediction_large_truth_count=int(((v3<1e4)&(y>=1e5)).sum()))
    dates=pd.to_datetime(table.iloc[:,0])
    report['training_calendar']=dict(start=str(dates.iloc[0]),end=str(dates.iloc[-1]),
        rows_per_date={str(k):int(v) for k,v in dates.dt.date.value_counts().sort_index().items()})
    path=args.output/'remaining_error_diagnostics.json'
    write(path,report)
    print(json.dumps(report,default=float),flush=True)

if __name__=='__main__':
    main()
