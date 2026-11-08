"""Pointwise consensus proximal moves across all seven calibrated assumptions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from grid_score_calibration import sha,write
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'robust_consensus';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text());frames=[pd.read_csv(root/'inputs'/r['filename']) for r in records]
    ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);scale=scores[0];base=ps[-1]
    raw=np.load(root/'results/support.npy');floor=np.load(root/'positive_floor_stress/support.npy');models=[]
    for name in ('balanced','sunday','native'):
        with np.load(root/f'results/posterior_{name}.npz') as z:q=z['probabilities']
        models.append((f'original_{name}',raw,q))
    for name in ('balanced','sunday'):
        with np.load(root/f'positive_floor_stress/posterior_{name}.npz') as z:q=z['probabilities']
        models.append((f'positive_floor_{name}',floor,q))
    for eta in (.25,1.):
        with np.load(root/f'stress_corrected/posterior_adversarial_{eta}.npz') as z:q=z['probabilities']
        models.append((f'adversarial_{eta}',raw,q))
    cached=[]
    for label,values,prob in models:
        y=torch.tensor(values,device='cuda',dtype=torch.float64);q=torch.tensor(prob,device='cuda',dtype=torch.float64)
        inv=torch.where(y>0,1/torch.clamp(y,min=1e-300),0);masks=[y>0,y>=10000,y>=100000]
        order=torch.argsort(y,dim=1);ys=torch.gather(y,1,order)
        cached.append((label,y,q,inv,masks,order,ys))
    def risks(p):
        point=torch.tensor(p,device='cuda',dtype=torch.float64);result=[]
        for label,y,q,inv,masks,order,ys in cached:
            e=abs(point[:,None]-y);r=[(q*e).sum()/len(p),torch.sqrt((q*e*e).sum()/len(p))]
            r.extend(100*(q*m*inv*e).sum()/(q*m).sum() for m in masks);result.append(torch.stack(r))
        return torch.stack(result).cpu().numpy()
    bank=json.loads((root/'affine_convex_bank/GRID_REPORT.json').read_text());rows=[]
    for boost in (1.,2.):
        prox_models=[]
        for label,y,q,inv,masks,order,ys in cached:
            weight=q/scale[0]
            for j,mask in enumerate(masks):
                freq=(q*mask).sum()/len(base);weight+=q*mask*inv*100*(boost if j==0 else 1)/(scale[j+2]*freq)
            cum=torch.cumsum(torch.gather(weight,1,order),1);prox_models.append((ys,cum,cum[:,-1]))
        for ar in bank['candidates']:
            if ar['constituent'] not in ('R70','GPU1','V2') or ar['strength'] not in (.02,.05,.1):continue
            affine=np.array(ar['affine_weights'])@ps;p0=torch.tensor(affine,device='cuda',dtype=torch.float64);minimum=torch.minimum(p0,torch.ones_like(p0))
            margin=scores[-1,1]-.00005-ar['rmse_interval'][1]
            def proximal(loglambda):
                lam=10**loglambda;points=[]
                for ys,cum,total in prox_models:
                    derivative=lam*(ys-p0[:,None])+2*cum-total[:,None];index=(derivative<0).sum(1)
                    previous=torch.gather(cum,1,torch.clamp(index-1,min=0)[:,None]).squeeze(1);previous=torch.where(index==0,0.,previous)
                    knot=torch.gather(ys,1,torch.clamp(index,max=ys.shape[1]-1)[:,None]).squeeze(1);knot=torch.where(index==ys.shape[1],torch.inf,knot)
                    point=torch.minimum(torch.maximum(torch.minimum(p0+(total-2*previous)/lam,knot),minimum),p0);points.append(point)
                point=torch.stack(points).max(0).values
                return point,float(torch.sqrt(torch.mean((point-p0)**2)))
            for fraction in (.5,.75):
                lo=-24.;hi=4.;budget=fraction*margin
                for _ in range(36):
                    mid=(lo+hi)/2;p,norm=proximal(mid)
                    if norm>budget:lo=mid
                    else:hi=mid
                p,norm=proximal(hi);pred=p.cpu().numpy();upper=ar['rmse_interval'][1]+norm+1e-6
                r=risks(pred);r[:,1]=upper;changes=100*(r/scores[-1]-1);gains=100*(1-(r/scale).mean(1)/np.mean(scores[-1]/scale))
                l1=float(abs(pred-base).mean())
                row=dict(label=f'robust_{len(rows)}',affine_source_label=ar['label'],affine_weights=ar['affine_weights'],mape_boost=boost,log_lambda=hi,
                         margin_fraction=fraction,delta_rms=norm,certified_rmse_upper=upper,affine_rmse_interval=ar['rmse_interval'],
                         model_metrics=r.tolist(),model_changes_pct_vs_v5=changes.tolist(),fixed_r70_gains_pct=gains.tolist(),
                         worst_r70_gain_pct=float(gains.min()),mean_absolute_change_vs_v5=l1,
                         eligible=bool(gains.min()>.2 and changes[:,[0,3,4]].max()<1 and l1<.025*scores[-1,0]))
                if row['eligible']:np.save(out/(row['label']+'.npy'),pred.reshape(289,273))
                rows.append(row);write(out/'PROGRESS.json',rows);print('ROBUST_GRID',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_r70_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));frame=frames[-1].copy();frame[frame.columns[1:]]=p
        path=out/'grid273_R70_ROBUST_CONSENSUS_V10.csv';frame.to_csv(path,index=False,float_format='%.10f');selected['candidate_sha256']=sha(path)
    write(out/'ROBUST_CONSENSUS_REPORT.json',dict(selected=selected,candidates=rows,model_labels=[m[0] for m in models],source_sha256=sha(Path(__file__)),
          official_result=None,independent_validation=False,portal_action=False,backbone_training=False))
    print('ROBUST_GRID_COMPLETE',json.dumps(selected),flush=True)
if __name__=='__main__':main()
