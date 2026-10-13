"""DEV-only residual diagnostics; hindsight oracle is not a deployable forecast."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'fusion_mean_next'))
import mean_run as known
b=known.b

def main():
    rows=[];out=[];data=b.Data()
    for origin in b.DEV:
        y=data.values[origin:origin+289];current=known.load(origin)['current']
        pure=np.load(ROOT.parent/f'lstm_pure_refine/runs/final/equal_average/{origin}.npy')
        e=current-y;f=pure-y
        loge=np.log1p(current)-np.log1p(y);logf=np.log1p(pure)-np.log1p(y)
        # This uses targets and is a diagnostic upper bound, never an input or candidate.
        choose=(abs(f).mean(0)<abs(e).mean(0))[None,:]
        oracle=np.where(choose,pure,current)
        base=b.metrics(y,current);om=b.metrics(y,oracle)
        out.append({'origin':origin,'raw_residual_correlation':float(np.corrcoef(e.ravel(),f.ravel())[0,1]),
            'log_residual_correlation':float(np.corrcoef(loge.ravel(),logf.ravel())[0,1]),
            'pure_closer_point_fraction':float((abs(f)<abs(e)).mean()),
            'hindsight_cell_selection_oracle_not_deployable':{'pure_cell_count':int(choose.sum()),'metric_gain_percent':{k:100*(1-om[k]/base[k]) for k in b.METRICS}}})
        for phase,a,z in [('early',0,96),('middle',96,192),('late',192,289)]:
            pm=b.metrics(y[a:z],pure[a:z]);cm=b.metrics(y[a:z],current[a:z])
            rows.append({'origin':origin,'group':phase,'kind':'horizon',**{k:100*(pm[k]/cm[k]-1) for k in b.METRICS}})
        for name,mask in [('low',y<3e5),('middle',(y>=3e5)&(y<1e6)),('high',y>=1e6)]:
            a=abs(f[mask]);z=abs(e[mask]);v=y[mask]
            rows.append({'origin':origin,'group':name,'kind':'true_load_evaluation_only','MAE':100*(a.mean()/z.mean()-1),'RMSE':100*(np.sqrt((a*a).mean()/(z*z).mean())-1),'MAPE':100*((a/v).mean()/(z/v).mean()-1)})
    b.write(ROOT/'diagnostics/development.json',{'origins':b.DEV,'records':out,'oracle_uses_targets_and_cannot_be_submitted':True})
    pd.DataFrame(rows).to_csv(ROOT/'diagnostics/development_slices.csv',index=False)
    print(pd.DataFrame([{k:v for k,v in row.items() if not isinstance(v,dict)} for row in out]).round(5).to_string(index=False))
    print(pd.DataFrame(rows).groupby(['kind','group']).mean(numeric_only=True).drop(columns='origin').round(3).to_string())

if __name__=='__main__':main()
