"""Recompute this round's saved forecasts using the canonical five metrics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
sys.path.insert(0,str(PARENT/'lstm_scratch'))
from lstm_lab.core import Data,METRICS,metrics,sha,read_json,write_json
ORIGINS=[576,720,864,1008,1152,1439]
DEV=[720,864,1008]
CURRENT='log_quantile40_l15_n150_joint5'

def reference(origin,kind):
    if kind=='strong':return PARENT/f'fusion_frontier/runs/final_models/{origin}/candidate.npy'
    return PARENT/f'fusion_balanced/followup_diverse/runs/{"development" if origin in DEV else "confirmation"}/{CURRENT}/{origin}.npy'

def evaluate(paths):
    data=Data();rows=[]
    for o in ORIGINS:
        path=paths[o];pred=np.load(path,allow_pickle=False);y=data.values[o:o+289]
        assert pred.shape==y.shape==(289,217)
        m=metrics(y,pred)
        err=abs(y-pred)
        independent=[err.mean(),np.linalg.norm(err.ravel())/np.sqrt(err.size),100*(err/y).mean(),100*(err[y>=3e5]/y[y>=3e5]).mean(),100*(err[y>=1e6]/y[y>=1e6]).mean()]
        np.testing.assert_allclose([m[k] for k in METRICS],independent,rtol=1e-12)
        row={'origin':o,'timestamp':str(data.timestamps[o]),'prediction_sha256':sha(path),'metrics':m}
        for key in ['current','strong']:
            refpath=reference(o,key);rm=metrics(y,np.load(refpath,allow_pickle=False))
            row[key]={'ratios':[m[k]/rm[k] for k in METRICS],'reference_sha256':sha(refpath)}
        rows.append(row)
    result={'folds':rows}
    for key in ['current','strong']:
        r=np.array([x[key]['ratios'] for x in rows])
        result[key]={'mean_gain_percent':float(100*(1-r.mean())),
            'metric_gains_percent':dict(zip(METRICS,(100*(1-r.mean(0))).tolist())),
            'fold_gains_percent':dict(zip(map(str,ORIGINS),(100*(1-r.mean(1))).tolist())),
            'improved_fold_count':int((r.mean(1)<1).sum()),'improved_mean_metric_count':int((r.mean(0)<1).sum()),
            'max_single_deterioration_percent':float(max(0,100*(r.max()-1)))}
    return result

def main():
    candidates={}
    for row in read_json(PARENT/'fusion_mean_next/runs/frozen.json')['selected']:
        name=row['name']
        candidates[name]={o:PARENT/f'fusion_mean_next/runs/{"development" if o in DEV else "confirmation"}/{name}/{o}.npy' for o in ORIGINS}
    for row in read_json(PARENT/'fusion_online_next/runs/frozen.json')['selected']:
        name=row['name']
        candidates['online_'+name]={o:PARENT/f'fusion_online_next/runs/{"development" if o in DEV else "confirmation"}/{name}/{o}.npy' for o in ORIGINS}
    for row in read_json(PARENT/'fusion_pure_bridge/runs/frozen.json')['selected']:
        name=row['name']
        candidates['bridge_'+name]={o:PARENT/f'fusion_pure_bridge/runs/{"development" if o in DEV else "confirmation"}/{name}/{o}.npy' for o in ORIGINS}
    candidates['bridge_three_seed_average']={o:PARENT/f'fusion_pure_bridge/runs/seed_predictions/smooth64_q45@150_g5_p0.01/equal_average/{o}.npy' for o in ORIGINS}
    output={name:evaluate(paths) for name,paths in candidates.items()}
    for row in read_json(PARENT/'fusion_mean_next/runs/handoff.json')['results']:
        calc=output[row['name']]
        for key in ['current','strong']:
            np.testing.assert_allclose(calc[key]['mean_gain_percent'],row[key]['mean_gain_percent'],atol=1e-10)
    flat=[]
    for name,result in output.items():
        for ref in ['current','strong']:
            r=result[ref];flat.append({'candidate':name,'reference':ref,**{k:v for k,v in r.items() if not isinstance(v,dict)},**r['metric_gains_percent']})
    write_json(ROOT/'runs/independent_audit.json',{'source_sha256':sha(__file__),'data':Data().fingerprint,'results':output,'repeated_historical_windows':True})
    pd.DataFrame(flat).to_csv(ROOT/'runs/independent_audit.csv',index=False)
    print(pd.DataFrame(flat).round(6).to_string(index=False))

if __name__=='__main__':main()
