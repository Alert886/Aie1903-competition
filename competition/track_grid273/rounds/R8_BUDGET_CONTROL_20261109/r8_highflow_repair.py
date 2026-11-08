"""Reverse the fusion: keep R8 low flows and repair high flows with R70/V5."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from grid_score_calibration import sha,write
def metrics(y,p):
    e=abs(y-p);return np.r_[e.mean(),np.sqrt(np.mean(e*e)),[100*np.mean(e[m]/y[m]) for m in (y>0,y>=10000,y>=100000)]]
def make(base,target,members,prob,gate_name,clipping,strength):
    flow=np.log10(np.maximum(base,1));other=np.log10(np.maximum(target,1))
    if gate_name.startswith('both'):
        level=float(gate_name[4:]);gate=np.clip(flow-level,0,1)*np.clip(other-level,0,1)
    elif gate_name.startswith('base'):
        level=float(gate_name[4:]);gate=np.clip(flow-level,0,1)
    else:
        high=prob[...,6:].sum(-1) if gate_name=='prob10k' else prob[...,7:].sum(-1)
        gate=high**2*np.clip(flow-3,0,1)
    consensus=1/(1+(members.std(0)/(members.mean(0)+1))**2);gate*=consensus
    delta=target-base
    if clipping=='bounded':delta=np.clip(delta,-.5*base,base)
    return np.maximum(base+strength*gate*delta,0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--gridroot',type=Path,required=True);a=ap.parse_args();out=a.root/'r8_highflow_repair';out.mkdir(exist_ok=True)
    truth=pd.read_csv(a.gridroot/'input/data/grid_train.csv').iloc[:,1:].to_numpy(float);scales=np.array([127380.5978,556363.2156,580.2534,49.1858,41.3050]);data={}
    for origin in (861,1150,1439,1728):
        members=np.load(a.gridroot/f'r8_aligned_20261107/members_{origin}.npy');base=np.exp(np.log(np.maximum(members,1e-12)).mean(0))
        if origin==1728:
            canonical=pd.read_csv(a.gridroot/'r8_aligned_20261107/R8_RESTORED.csv').iloc[:,1:].to_numpy(float)
            np.testing.assert_allclose(base,canonical,rtol=1e-7,atol=1e-6);base=canonical
        v5=np.load(a.gridroot/f'v5_reference_windows_20261107/prediction_{origin}.npy')
        r70=np.load(a.gridroot/f'rebuilt/predictions/{origin}/grand_pareto_5m.npy')
        with np.load(a.root/f'tree_calendar_training/outputs_{origin}.npz') as z:prob=z['regime']
        data[origin]=(base,{'v5':v5,'r70':r70},members,prob)
    rows=[]
    for target_name in ('v5','r70'):
        for gate in ('both3','both4','both5','base4','base5','prob10k','prob100k'):
            for clipping in ('bounded','full'):
                for strength in (.25,.5,.75,1.):
                    predictions={o:make(base,targets[target_name],members,prob,gate,clipping,strength) for o,(base,targets,members,prob) in data.items()}
                    checks=[]
                    for o in (861,1150,1439):
                        m=metrics(truth[o:o+289],predictions[o]);v5m=metrics(truth[o:o+289],data[o][1]['v5']);r8m=metrics(truth[o:o+289],data[o][0])
                        checks.append(dict(origin=o,metrics=m.tolist(),changes_pct_vs_v5=(100*(m/v5m-1)).tolist(),changes_pct_vs_r8=(100*(m/r8m-1)).tolist(),
                                           fixed_r70_gain_pct_vs_v5=float(100*(1-np.mean(m/scales)/np.mean(v5m/scales)))))
                    dev=min(r['fixed_r70_gain_pct_vs_v5'] for r in checks[:2]);retro=checks[2]['fixed_r70_gain_pct_vs_v5']
                    cost=max(max(np.array(c['changes_pct_vs_v5'])[[0,1,3,4]]) for c in checks)
                    eligible=bool(dev>.3 and retro>.3 and cost<2.)
                    row=dict(label=f'r8_repair_{len(rows)}',target=target_name,gate=gate,clipping=clipping,strength=strength,checks=checks,
                             minimum_dev_gain_pct=dev,retrospective_gain_pct=retro,max_other_cost_pct=cost,eligible=eligible)
                    if eligible:np.save(out/(row['label']+'.npy'),predictions[1728])
                    rows.append(row)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['minimum_dev_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));frame=pd.read_csv(a.gridroot/'input/data/grid_test.csv');frame[frame.columns[1:]]=p
        csv=out/'grid273_R70_R8_HIGHFLOW_REPAIR_V11.csv';frame.to_csv(csv,index=False,float_format='%.10f');selected['candidate_sha256']=sha(csv)
    write(out/'REPORT.json',dict(selected=selected,candidates=rows,source_sha256=sha(Path(__file__)),official_result=None,independent_validation=False,
              method='R8 anchor with R70/V5 high-flow repairs; public true-label historical checks. No new backbone training in this step.'))
    print(json.dumps(dict(selected=selected,top=[{k:r[k] for k in ('label','target','gate','strength','minimum_dev_gain_pct','retrospective_gain_pct','max_other_cost_pct','eligible')} for r in sorted(rows,key=lambda r:-r['minimum_dev_gain_pct'])[:6]])),flush=True)
if __name__=='__main__':main()
