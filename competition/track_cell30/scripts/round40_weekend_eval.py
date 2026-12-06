"""Evaluate controlled retraining; keep weekday stress and Sunday half-day separate."""
import numpy as np
import pandas as pd
from round33_protocol import ROOT,OUTER,H,METRICS,data,metrics,evaluate,read,write,sha

OUT=ROOT.parent/'round40_cell30_weekend_20261103'
ORIGINS=[576,1008,1439,1728]
SPECS={'equal':1.,'weekend_priority':.05,'weekend_only':0.}
SEEDS=[42,1903]


def clock_design(dates):
    dates=pd.DatetimeIndex(dates);phase=(dates.hour*60+dates.minute).to_numpy()*2*np.pi/1440
    return np.column_stack([np.ones(len(dates)),*[f(k*phase) for k in range(1,7) for f in [np.sin,np.cos]]])


def fourier(values,dates,o,weight):
    dates=pd.DatetimeIndex(dates);x=clock_design(dates[:o]);xf=clock_design(dates[o:o+H])
    w=np.where(dates[:o].dayofweek>=5,1.,weight).astype(float);w/=w.sum()
    penalty=np.diag([0.]+[.01]*12)
    coeff=np.linalg.solve(x.T@(w[:,None]*x)+penalty,x.T@(w[:,None]*np.log1p(values[:o])))
    raw=xf@coeff;limit=np.log1p(3*np.max(values[:o],axis=0))
    p=np.expm1(np.clip(raw,0,limit));assert p.shape==(H,30) and np.isfinite(p).all() and (p>=0).all()
    return p,dict(origin=o,weekday_weight=weight,coefficients=coeff.tolist(),ridge=.01,
        clipped_values=int(((raw<0)|(raw>limit)).sum()),training_rows=o,last_training_label=o-1,
        weekend_weight_mass=float(w[dates[:o].dayofweek>=5].sum()),log1p_prediction_upper_bound=limit.tolist())


def main(run_name='runs'):
    destination=OUT if run_name=='runs' else OUT/'evaluation2000'
    destination.mkdir(exist_ok=True)
    y,train,template=data();dates=pd.date_range(pd.to_datetime(train.iloc[0,0]),periods=len(y)+H,freq='5min')
    b={o:np.load(ROOT.parent/f'round36_cell30_robust_20261103/flow_worst_day/prediction_{o}.npy') for o in ORIGINS}
    pool={'R36':b};metadata={}
    for name,weight in SPECS.items():
        members={}
        for seed in SEEDS:
            ps={}
            for o in ORIGINS:
                folder=OUT/run_name/name/f's{seed}'/str(o)
                ps[o]=np.load(folder/'prediction.npy');m=read(folder/'complete.json')
                assert m['last_training_label']<o and m['reload_equal'] and m['seed']==seed
            members[seed]=ps;pool[f'lstm_{name}_s{seed}']=ps
        pool[f'lstm_{name}']={o:np.mean([members[s][o] for s in SEEDS],axis=0) for o in ORIGINS}
        if name=='weekend_only' and (OUT/run_name/'weekend_constant_flag_replay.json').exists():
            pool['lstm_weekend_only_constant_flag']={o:np.mean([np.load(OUT/run_name/name/f's{s}'/str(o)/'prediction_constant_weekend.npy') for s in SEEDS],axis=0) for o in ORIGINS}
        ps={};records=[]
        for o in ORIGINS:
            ps[o],m=fourier(y,dates,o,weight);records.append(m)
            folder=destination/f'fourier/{name}';folder.mkdir(parents=True,exist_ok=True)
            np.save(folder/f'prediction_{o}.npy',ps[o])
        pool[f'fourier_{name}']=ps;metadata[name]=records
    mixed={o:np.maximum(b[o]+.25*np.clip(pool['lstm_weekend_priority'][o]-b[o],-.2*b[o],.2*b[o]),0) for o in ORIGINS}
    pool['R36_weekend_lstm_bounded']=mixed
    results={};rows=[];folds=[]
    for name,ps in pool.items():
        rr=evaluate(y,ps,b);results[name]=rr
        rows.append(dict(model=name,**rr['pooled_metrics']))
        for i,o in enumerate(OUTER):folds.append(dict(model=name,origin=o,**dict(zip(METRICS,rr['scores'][i]))))
    # Legitimate Sunday afternoon holdout: training ends at Sunday 11:55.
    o=146;steps=144;truth=y[o:o+steps]
    sunday_predictions={}
    for seed in SEEDS:sunday_predictions[f'lstm_s{seed}']=np.load(OUT/run_name/f'weekend_priority/s{seed}/{o}/prediction.npy')[:steps]
    sunday_predictions['lstm_two_seed']=np.mean([sunday_predictions[f'lstm_s{s}'] for s in SEEDS],axis=0)
    p,m=fourier(y,dates,o,.05);sunday_predictions['fourier']=p[:steps]
    sunday_predictions['last_value']=np.broadcast_to(y[o-1],truth.shape).copy()
    sunday_predictions['prefix_mean']=np.broadcast_to(y[:o].mean(0),truth.shape).copy()
    srows=[dict(model=k,**dict(zip(METRICS,metrics(truth,p)))) for k,p in sunday_predictions.items()]
    exports={
        'cell30_R40_WEEKEND_PRIORITY_LSTM.csv':'lstm_weekend_priority',
        'cell30_R40_WEEKEND_ONLY_LSTM.csv':'lstm_weekend_only_constant_flag' if 'lstm_weekend_only_constant_flag' in pool else 'lstm_weekend_only',
        'cell30_R40_WEEKEND_PRIORITY_FOURIER.csv':'fourier_weekend_priority',
        'cell30_R40_R36_WEEKEND_BOUNDED.csv':'R36_weekend_lstm_bounded',
    }
    files={}
    for filename,name in exports.items():
        frame=template.copy();frame.iloc[:,1:]=pool[name][1728]
        path=destination/filename;frame.to_csv(path,index=False,float_format='%.10f');check=pd.read_csv(path)
        assert check.shape==(289,31) and list(check)==list(template) and check.iloc[:,0].equals(template.iloc[:,0])
        values=check.iloc[:,1:].to_numpy();assert np.isfinite(values).all() and (values>=0).all()
        np.testing.assert_allclose(values,pool[name][1728],rtol=1e-10,atol=1e-8)
        files[filename]=dict(model=name,sha256=sha(path),submission=False)
    pd.DataFrame(rows).to_csv(destination/'weekday_stress_scores.csv',index=False)
    pd.DataFrame(folds).to_csv(destination/'weekday_per_fold.csv',index=False)
    pd.DataFrame(srows).to_csv(destination/'sunday_halfday_scores.csv',index=False)
    write(destination/'results.json',dict(training_runs=run_name,weekday_stress=results,sunday_halfday=srows,files=files,fourier_models=metadata,
        sunday_probe=dict(origin=146,steps=144,start=str(dates[146]),end=str(dates[289]),
                          caveat='Only Sunday morning training. All training targets are weekend, so this probe cannot distinguish weekday weights.'),
        official_score_prediction=False,submission=False))
    print('WEEKDAY_STRESS');print(pd.DataFrame(rows).to_string(index=False))
    print('SUNDAY_HALF_DAY_ONLY');print(pd.DataFrame(srows).to_string(index=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--runs',choices=['runs','runs2000'],default='runs')
    main(p.parse_args().runs)
