"""Development-only metric-contribution diagnosis; no fitting or confirmation access."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'fusion_next'
sys.path.insert(0,str(PREV))
from support import Data,DEV,METRICS,current,metrics,write_json,sha


def main():
    data=Data();rows=[];directions=[]
    for o in DEV:
        y=data.values[o:o+289];old=current(o);p=np.load(PREV/f'runs/tradeoff/seed42/{o}.npy')
        error=np.abs(p-y);old_error=np.abs(old-y)
        for scope,values in [('true_flow_diagnostic_only',y),('predicted_flow',p)]:
            groups=np.digitize(values,[3e5,1e6])
            for g in range(3):
                m=groups==g
                rows.append({'origin':o,'grouping':scope,'group':g,'count':int(m.sum()),
                    'observation_share':float(m.mean()),'mae_share':float(error[m].sum()/error.sum()),
                    'squared_error_share':float((error[m]**2).sum()/(error**2).sum()),
                    'mape_share':float((error[m]/y[m]).sum()/(error/y).sum()),
                    'mape_change_percentage_points':float(((error-old_error)/y*m).mean()*100),
                    'mean_prediction_change':float((p-old)[m].mean()),
                    'underforecast_rate':float((p[m]<y[m]).mean())})
        ref=metrics(y,p)
        candidates={'residual_tree':np.load(PREV/f'runs/selected_tree/{o}/log_l1_l7_n300.npy'),
                    'cycle_lstm':np.load(PREV/f'runs/neural/cycle_lstm_l144_q0.4_m0.25_k73/seed42/{o}/prediction0600.npy')}
        for name,q in candidates.items():
            q=np.expm1(np.log1p(p)+np.clip(np.log1p(q)-np.log1p(p),-np.log(1.5),np.log(1.5)))
            for g in range(3):
                delta=(q-p)*(np.digitize(p,[3e5,1e6])==g)
                new=metrics(y,np.maximum(p+.01*delta,0))
                directions.append({'origin':o,'source':name,'group':g,
                    **{k:100*(1-new[k]/ref[k]) for k in METRICS}})
    HERE.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(HERE/'metric_contributions_dev.csv',index=False)
    pd.DataFrame(directions).to_csv(HERE/'one_percent_directions_dev.csv',index=False)
    grouped=pd.DataFrame(rows).groupby(['grouping','group']).mean(numeric_only=True).reset_index()
    write_json(HERE/'diagnosis.json',{'scope':'Development only; true-flow groups are diagnostics, never prediction features.',
        'contributions':grouped.to_dict('records'),'sources':{'data':data.fingerprint,'code_sha256':sha(__file__)}})
    print(grouped[['grouping','group','observation_share','mae_share','squared_error_share','mape_share','mape_change_percentage_points']].to_string(index=False))
    print(pd.DataFrame(directions).groupby(['source','group'])[METRICS].mean().round(5).to_string())


if __name__=='__main__':main()
