"""Low-flow Bayes corrections in a certified RMSE ball around scored affine models."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from grid_score_calibration import sha,write,metric

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'prox_guard_corrected';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    rowspec=json.loads((root/'inputs/scored_files.json').read_text());frames=[pd.read_csv(root/'inputs'/r['filename']) for r in rowspec]
    ps=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in rowspec]);base=ps[-1];scale=scores[0]
    report=json.loads((root/'affine_convex_bank/GRID_REPORT.json').read_text());assert any('affine_weights' in r for r in report['candidates'])
    values=np.load(root/'results/support.npy');qs=[]
    for name in ('balanced','sunday','native'):
        with np.load(root/f'results/posterior_{name}.npz') as z:qs.append(z['probabilities'])
    y=torch.tensor(values,device='cuda',dtype=torch.float64);q=torch.tensor(np.stack(qs),device='cuda',dtype=torch.float64)
    inv=torch.where(y>0,1/torch.clamp(y,min=1e-300),0);masks=[y>0,y>=10000,y>=100000]
    order=torch.argsort(y,dim=1);sorted_y=torch.gather(y,1,order)
    def risks(point):
        p=torch.tensor(point,device='cuda',dtype=torch.float64);e=abs(p[:,None]-y)
        r=[(q*e).sum((1,2))/len(p),torch.sqrt((q*e*e).sum((1,2))/len(p))]
        for mask in masks:r.append(100*(q*mask*inv*e).sum((1,2))/(q*mask).sum((1,2)))
        return torch.stack(r,1).cpu().numpy()
    candidates=[]
    for boost in (1.,2.):
        weight=q.mean(0)/scale[0]
        for j,mask in enumerate(masks):
            frequency=(q*mask).sum((1,2))/len(base)
            coefficient=boost if j==0 else 1.
            weight+=(q*mask*inv*100*coefficient/(scale[j+2]*frequency[:,None,None])).mean(0)
        sw=torch.gather(weight,1,order);cum=torch.cumsum(sw,1);total=cum[:,-1]
        for ar in report['candidates']:
            if 'affine_weights' not in ar:continue
            affine=np.array(ar['affine_weights'])@ps;upper=ar['rmse_interval'][1]
            margin=scores[-1,1]-.00005-upper
            if margin<=0 or np.min(affine)<=0:continue
            p0=torch.tensor(affine,device='cuda',dtype=torch.float64);floor=torch.minimum(p0,torch.ones_like(p0))
            def prox(log_lambda):
                lam=10**log_lambda
                derivative=lam*(sorted_y-p0[:,None])+2*cum-total[:,None]
                index=(derivative<0).sum(1);previous=torch.gather(cum,1,torch.clamp(index-1,min=0)[:,None]).squeeze(1)
                previous=torch.where(index==0,0.,previous)
                knot=torch.gather(sorted_y,1,torch.clamp(index,max=y.shape[1]-1)[:,None]).squeeze(1)
                knot=torch.where(index==y.shape[1],torch.inf,knot)
                point=torch.minimum(p0+(total-2*previous)/lam,knot)
                point=torch.minimum(torch.maximum(point,floor),p0)
                return point,float(torch.sqrt(torch.mean((point-p0)**2)))
            for fraction in (.25,.5,.75):
                budget=fraction*margin;lo=-24.;hi=4.
                for _ in range(38):
                    mid=(lo+hi)/2;point,norm=prox(mid)
                    if norm>budget:lo=mid
                    else:hi=mid
                point,norm=prox(hi);pred=point.cpu().numpy();cert=upper+norm+1e-6
                expected=risks(pred);expected[:,1]=cert
                changes=100*(expected/scores[-1]-1);gains=100*(1-(expected/scale).mean(1)/np.mean(scores[-1]/scale))
                relative_gains=100*(1-(expected/scores[-1]).mean(1))
                l1=float(abs(pred-base).mean());l2=float(np.sqrt(np.mean((pred-base)**2)))
                eligible=bool(gains.min()>.5 and changes[:,[0,3,4]].max()<1.5 and changes[:,2].max()<-5 and cert<scores[-1,1] and l1<=.025*scores[-1,0])
                row=dict(label=f'prox_{len(candidates)}',base_affine_label=ar['label'],affine_weights=ar['affine_weights'],mape_boost=boost,
                         margin_fraction=fraction,log_lambda=hi,delta_rms=norm,certified_rmse_upper=cert,affine_rmse_interval=ar['rmse_interval'],
                         expected_metrics_with_rmse_upper=expected.tolist(),model_changes_pct_vs_v5=changes.tolist(),
                         fixed_r70_composite_gain_pct=gains.tolist(),mean_relative_gain_pct_vs_v5=relative_gains.tolist(),
                         worst_r70_gain_pct=float(gains.min()),mean_absolute_change_vs_v5=l1,rms_change_vs_v5=l2,
                         conditional_mae_upper=float(scores[-1,0]+l1),eligible=eligible)
                if eligible:np.save(out/(row['label']+'.npy'),pred.reshape(289,273))
                candidates.append(row);print('GRID_PROX',json.dumps(row),flush=True)
                write(out/'PROGRESS.json',candidates)
    selected=max((r for r in candidates if r['eligible']),key=lambda r:r['worst_r70_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));frame=frames[-1].copy();frame[frame.columns[1:]]=p
        path=out/'grid273_R70_PROTECTED_PROX_V9.csv';frame.to_csv(path,index=False,float_format='%.10f')
        np.testing.assert_allclose(pd.read_csv(path).iloc[:,1:],p,rtol=1e-14,atol=1e-8);selected['candidate_sha256']=sha(path)
    write(out/'PROX_GUARD_REPORT.json',dict(candidates=candidates,selected=selected,source_sha256=sha(Path(__file__)),
          official_result=None,independent_validation=False,backbone_training=False,gpu_point_decision=True,
          certificate='RMSE(new) <= exact affine RMSE upper + RMS(new-affine). Requires scored-file identity and unchanged pooled scorer/targets; other four risks are model estimates.'))
    print('GRID_PROX_FINISHED',json.dumps(selected),flush=True)
if __name__=='__main__':main()
