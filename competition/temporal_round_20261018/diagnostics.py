"""DEV-only error decomposition. Future-assisted examples are diagnostics, never forecasts."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent;P=R.parent
DEV=[720,864,1008];SCALES=[3,6,12]
G=P/'foundation_gate_20261018/runs/final/load1000000_all_exclude_M6'
TRAIN=P/'lstm_scratch/data/cell_217_train.csv'
KEYS=['MAE','RMSE','MAPE','M3','M6']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):
    assert not p.exists(),str(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metrics(y,p):
    e=abs(p-y);return np.array([e.mean(),np.sqrt(np.mean(e*e)),100*np.mean(e/y),
        100*np.mean((e/y)[y>=300000]),100*np.mean((e/y)[y>=1000000])])
def register():
    paths=[TRAIN,Path(__file__),*[G/f'{o}.npy' for o in DEV]]
    write(R/'diagnostic_protocol.json',dict(created_unix=time.time(),development=DEV,scales=SCALES,
        current_reference=G.relative_to(P).as_posix(),source_sha256={p.relative_to(P).as_posix():sha(p) for p in paths},
        hypothesis='Coarse independent forecasts might correct block-level errors while keeping existing fine structure. This decomposition tests available error structure, not achievable gains.',
        finite_diagnostics='First288 points reshape into nonoverlapping blocks anchored at each origin. Decompose squared error into block mean and zero-mean within-block components. Report original per-cell and global proportions, native block-average errors, and one oracle scaling using true DEV block means. Final289th point remains untouched in oracle.',
        future_assisted_oracle=True,oracle_never_used_for_training_or_prediction=True,no_CONF=True,
        sources=[dict(url='https://fpp.robjhyndman.com/publications/temporal-hierarchies/',use='Aggregation and reconciliation motivation, not a guaranteed improvement'),
            dict(url='https://arxiv.org/abs/2407.02367',use='Counterpoint: under examined temporal ARIMA settings bottom-up can be optimal; aggregation alone is not a promise')]))
    print('DIAGNOSTIC_REGISTERED',sha(R/'diagnostic_protocol.json'))
def run():
    protocol=read(R/'diagnostic_protocol.json')
    for name,h in protocol['source_sha256'].items():assert sha(P/name)==h,name
    frame=pd.read_csv(TRAIN);values=frame.iloc[:,1:].to_numpy(dtype=np.float64)
    assert values.shape==(1728,217) and (values>0).all()
    rows=[];ratios={k:[] for k in SCALES}
    for o in DEV:
        y=values[o:o+289];g=np.load(G/f'{o}.npy',allow_pickle=False);base=metrics(y,g)
        assert g.shape==(289,217) and np.isfinite(g).all() and (g>=0).all()
        for k in SCALES:
            yy=y[:288].reshape(-1,k,217);gg=g[:288].reshape(-1,k,217);error=gg-yy
            block=error.mean(1,keepdims=True);within=error-block
            energy=np.sum(error*error);lo=float(np.sum(np.broadcast_to(block,error.shape)**2));hi=float(np.sum(within*within))
            assert np.isclose(lo+hi,energy,rtol=1e-12)
            cell_energy=np.sum(error*error,axis=(0,1));cell_low=k*np.sum(block[:,0]**2,axis=0)
            fraction=cell_low/np.maximum(cell_energy,1e-30)
            oracle=g.copy();mean_g=gg.mean(1);mean_y=yy.mean(1)
            factor=mean_y/np.maximum(mean_g,1e-30);corrected=gg*factor[:,None,:]
            zero=mean_g<=1e-30;corrected=np.where(zero[:,None,:],mean_y[:,None,:],corrected)
            assert np.allclose(corrected.mean(1),mean_y,rtol=1e-12)
            oracle[:288]=corrected.reshape(288,217);assert np.array_equal(oracle[288],g[288])
            ratio=metrics(y,oracle)/base;ratios[k].append(ratio)
            rows.append(dict(origin=o,scale=k,minutes=5*k,block_error_energy_fraction=lo/energy,
                within_error_energy_fraction=hi/energy,cell_block_fraction_quantiles=dict(zip(['q10','q50','q90'],np.quantile(fraction,[.1,.5,.9]).tolist())),
                aggregated_prediction_metrics=dict(zip(KEYS,metrics(mean_y,mean_g).tolist())),
                future_assisted_oracle_mean_gain_percent=float(100*(1-ratio.mean())),
                future_assisted_oracle_metric_gain_percent=dict(zip(KEYS,(100*(1-ratio)).tolist()))))
    summary={str(k):dict(mean_block_error_energy_fraction=float(np.mean([r['block_error_energy_fraction'] for r in rows if r['scale']==k])),
        future_assisted_oracle_mean_gain_percent=float(100*(1-np.stack(ratios[k]).mean())),
        future_assisted_oracle_metric_gain_percent=dict(zip(KEYS,(100*(1-np.stack(ratios[k]).mean(0))).tolist()))) for k in SCALES}
    write(R/'diagnostics_development.json',dict(protocol_sha256=sha(R/'diagnostic_protocol.json'),rows=rows,summary=summary,
        not_model_performance=True,not_achievable_gain_estimate=True,not_formal_upper_bound=True,no_new_forecast_saved=True,CONF_read=False))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run']);args=p.parse_args();globals()[args.mode]()
