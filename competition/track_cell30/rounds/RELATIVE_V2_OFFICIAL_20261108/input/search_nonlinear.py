"""Stronger relative-error actions screened under seven predictive assumptions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import upgrade_scores as lib
from upgrade_eight import action

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    out=root/'nonlinear_search';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text());scale=np.array(records[-1]['metrics'])
    frame=pd.read_csv(root/'inputs'/records[-1]['filename']);base=frame.iloc[:,1:].to_numpy(float).ravel()
    original=np.load(root/'inputs/synthetic_support.npy',allow_pickle=False);qs=[];models=[]
    for share in (.35,.5,.75):
        with np.load(root/f'results8/posterior_{share}.npz',allow_pickle=False) as z:q=z['probabilities']
        qs.append(q);models.append((original,q))
    for width in (.8,1.25):
        support=np.load(root/f'stress/width_{width}/support.npy',allow_pickle=False)
        for share in (.35,.75):
            with np.load(root/f'stress/width_{width}/posterior_{share}.npz',allow_pickle=False) as z:q=z['probabilities']
            models.append((support,q))
    cached=[]
    for y,q in models:
        yt=torch.tensor(y,device='cuda',dtype=torch.float64);qt=torch.tensor(q,device='cuda',dtype=torch.float64)
        inv=torch.where(yt>0,1/torch.clamp(yt,min=1e-20),0);masks=[yt>0,yt>=300000,yt>=1000000]
        cached.append((yt,qt,inv,masks))
    def risk(p):
        pt=torch.tensor(p,device='cuda',dtype=torch.float64);result=[]
        for y,q,inv,masks in cached:
            e=abs(pt[:,None]-y);r=[(q*e).sum()/len(p),torch.sqrt((q*e*e).sum()/len(p))]
            r.extend(100*(q*e*inv*m).sum()/(q*m).sum() for m in masks)
            result.append(torch.stack(r))
        return torch.stack(result).cpu().numpy()
    rows=[]
    weights_list=((1,1,2,1,2),(1,1,3,1,2),(1,1,4,1,3),(1,2,3,1,3),(1,1,3,2,3))
    for wi,weights in enumerate(weights_list):
        acts=np.stack([action(base,q,original,scale,weights,.4) for q in qs]);np.save(out/f'actions_{wi}.npy',acts)
        ds=acts-base;same=(ds.min(0)>0)|(ds.max(0)<0)
        delta=np.where(same,np.sign(ds[0])*np.min(abs(ds),0),0.)
        for strength in (.25,.5,.75,1.):
            p=base+strength*delta;risks=risk(p);changes=100*(risks/scale-1);gains=-changes.mean(1)
            norms=[float(abs(p-base).mean()/scale[0]),float(np.sqrt(np.mean((p-base)**2))/scale[1])]
            row=dict(label=f'nonlinear_search_{len(rows)}',kind='nonlinear',objective_weights=list(weights),action_trust=.4,
                     strength=strength,action_index=wi,eligible=bool(changes.max()<=.1 and gains.min()>.5 and max(norms)<=.12),
                     expected_metrics=risks.tolist(),model_changes_pct=changes.tolist(),worst_mean_gain_pct=float(gains.min()),
                     maximum_metric_regression_pct=float(changes.max()),norms=norms,
                     maximum_point_relative_change=float(np.max(abs(p-base)/base)),rmse_is_estimated=True)
            np.save(out/(row['label']+'.npy'),p.reshape(289,30));rows.append(row)
            print('NONLINEAR_SEARCH',json.dumps(row),flush=True)
        lib.write(out/'NONLINEAR_SEARCH_REPORT.json',dict(candidates=rows,selected=None,official_result=None))
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_mean_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));assert np.isfinite(p).all() and (p>0).all()
        ff=frame.copy();ff[ff.columns[1:]]=p;path=out/'CELL30_20261108_RELATIVE_V2.csv'
        ff.to_csv(path,index=False,float_format='%.10f');np.testing.assert_allclose(pd.read_csv(path).iloc[:,1:],p,rtol=1e-14,atol=1e-8)
        selected['csv_sha256']=lib.sha(path)
    lib.write(out/'NONLINEAR_SEARCH_REPORT.json',dict(candidates=rows,selected=selected,official_result=None,
               independent_validation=False,source_sha256=lib.sha(Path(__file__))))
    print('FINISHED_NONLINEAR',json.dumps(selected),flush=True)
if __name__=='__main__':main()
