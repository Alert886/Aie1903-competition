"""Evaluation-only attribution of percentage error; never used to fit predictors."""
from round05_protocol import *

def main():
    d=Data();rows=[]
    names=['previous_pure','point_log_500_point','quantile_log_500_q45',
           'quantile_log_500_risk','quantile_sqrt_500_risk']
    for name in names:
        for o in ORIGINS[:-1]:
            folder=RUN/'robust_lstm_20261101/ensemble/control_500' if name=='previous_pure' else OUT/'pure/ensemble'/name
            p=np.load(folder/f'pure_{o}.npy');y=d.values[o:o+289]
            relative=np.where(y>0,abs(p-y)/np.maximum(y,1e-12),0)
            groups=[('positive_low',(y>0)&(y<THRESHOLDS[0])),
                    ('mid',(y>=THRESHOLDS[0])&(y<THRESHOLDS[1])),('high',y>=THRESHOLDS[1])]
            for label,mask in groups:
                rows.append(dict(name=name,origin=o,group=label,n=int(mask.sum()),
                    mape=float(100*relative[mask].mean()) if mask.any() else None,
                    share_of_total_mape_error=float(relative[mask].sum()/max(relative.sum(),1e-12)),
                    mean_truth=float(y[mask].mean()) if mask.any() else None,
                    mean_prediction=float(p[mask].mean()) if mask.any() else None))
    write(OUT/'pure/lowflow_diagnostic.json',dict(rows=rows,source=sha(__file__),
        warning='Evaluation attribution only. Origins overlap; group-conditioned truth is never a prediction feature.'))
    for name in names:
        low=[r for r in rows if r['name']==name and r['group']=='positive_low']
        print('LOWFLOW05',TRACK,name,'mean_low_mape',np.mean([r['mape'] for r in low]),
              'mean_low_share',np.mean([r['share_of_total_mape_error'] for r in low]),flush=True)

if __name__=='__main__':main()
