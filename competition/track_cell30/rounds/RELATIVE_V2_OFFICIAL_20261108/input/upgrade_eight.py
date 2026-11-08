"""Eight-score GPU calibration, broad affine search, and nonlinear Bayes actions."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
import upgrade_scores as lib

class Risk(lib.Risk):
    def __init__(self,*args):
        super().__init__(*args)
        k=len(self.basis);self.weights=np.r_[np.eye(k),-np.ones((1,k))]

def affine(engine,trust,cap,weights):
    scale=engine.scores[-1];basis=engine.basis;base=engine.base;k=len(basis)
    weights=np.array(weights,dtype=float);weights/=weights.sum()
    def objective(x):
        risk,jac,_,_=engine.eval(x);v=(risk/scale*weights).sum(1);ix=np.argmax(v)
        return v[ix]+.000005*(x@x),(jac[ix]/scale[:,None]*weights[:,None]).sum(0)+.00001*x
    def con(x):
        risk,_,p,interval=engine.eval(x);d=p-base
        return np.r_[(1.0015-risk/scale).ravel(),cap-interval[1]/scale[1],
                     trust-np.max(abs(d)/np.maximum(base,1)),.08-abs(d).mean()/scale[0],.10-np.sqrt(np.mean(d*d))/scale[1]]
    rows=[]
    for seed in (0,1):
        initial=np.zeros(k)
        if seed:initial[:4]=[-.6,.05,-.1,.05]
        r=minimize(objective,initial,jac=True,method='SLSQP',bounds=[(-3.,3.)]*k,
                   constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=160,ftol=2e-10))
        if con(r.x).min()>=-2e-7:rows.append((objective(r.x)[0],r))
    if not rows:return dict(kind='affine',trust=trust,rmse_cap=cap,eligible=False)
    _,r=min(rows,key=lambda v:v[0]);risk,_,pred,interval=engine.eval(r.x)
    changes=100*(risk/scale-1);gains=-changes.mean(1)
    return dict(kind='affine',trust=trust,rmse_cap=cap,objective_weights=weights.tolist(),eligible=bool(gains.min()>.1),
                coefficients=r.x.tolist(),affine_weights=np.r_[r.x,1-r.x.sum()].tolist(),expected_metrics=risk.tolist(),
                model_changes_pct=changes.tolist(),worst_mean_gain_pct=float(gains.min()),rmse_interval=interval,
                max_point_relative_change=float(np.max(abs(pred-base)/base)),solver_success=bool(r.success),constraint_min=float(con(r.x).min()))

def action(base,q,values,scale,metric_weights,trust):
    # Convex action for one predictive distribution; RMSE couples all points.
    device='cuda';to=lambda x:torch.tensor(x,device=device,dtype=torch.float64)
    y=to(values);qt=to(q);bt=to(base);w=to(metric_weights)
    inv=torch.where(y>0,1/torch.clamp(y,min=1e-20),0)
    mean=(qt*y).sum(1);second=(qt*y*y).sum(1)
    absolute=qt*(w[0]/scale[0])
    for i,threshold in enumerate((0,300000,1000000)):
        mask=y>0 if threshold==0 else y>=threshold
        freq=(qt*mask).sum()/len(base)
        absolute+=qt*mask*100*inv*w[i+2]/(scale[i+2]*freq)
    point=bt.clone()
    for _ in range(18):
        rms=torch.sqrt(torch.clamp((point*point-2*point*mean+second).mean(),min=1))
        low=(1-trust)*bt;high=(1+trust)*bt
        for _ in range(25):
            mid=(low+high)/2
            derivative=(absolute*torch.where(mid[:,None]>=y,1.,-1.)).sum(1)+w[1]*(mid-mean)/(scale[1]*rms)
            derivative+=.005*(mid/bt-1)/bt
            high=torch.where(derivative>0,mid,high);low=torch.where(derivative>0,low,mid)
        point=(low+high)/2
    return point.cpu().numpy()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    root=a.root;out=root/'results8';out.mkdir(exist_ok=True);torch.set_num_threads(4);assert torch.cuda.is_available()
    records=json.loads((root/'inputs/scored_files.json').read_text());assert len(records)==8
    frames=[]
    for rec in records:
        path=root/'inputs'/rec['filename'];assert lib.sha(path)==rec['sha256'];frames.append(pd.read_csv(path))
    assert all(f.shape==(289,31) and f.columns.equals(frames[0].columns) and f.timestamp.equals(frames[0].timestamp) for f in frames)
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);base=preds[-1];scale=scores[-1]
    values=np.load(root/'inputs/synthetic_support.npy',allow_pickle=False)
    d=np.mean((preds[:,None]-preds[None])**2,2);gram=(scores[:,1,None]**2+scores[None,:,1]**2-d)/2
    eigen=np.linalg.eigvalsh(gram);assert eigen.min()>-2000,eigen
    print('GRAM',eigen.tolist(),flush=True)
    qs=[];fits=[]
    for share in (.35,.5,.75):
        q,rec=lib.fit(values,preds,scores,share,out);qs.append(q);fits.append(rec)
    lib.write(out/'CALIBRATION_FITS.json',fits)
    assert max(f['score_fit_error_max_pct'] for f in fits)<.02,fits
    engine=Risk(qs,values,preds,scores);rows=[]
    for trust,cap in ((.06,.999),(.12,.999),(.20,.999),(.35,.999),(.20,.997),(.35,.997),(.35,.99)):
        for weights in ((1,1,1,1,1),(1,1,1.5,1,1.5)):
            row=affine(engine,trust,cap,weights);row['label']=f'affine8_{len(rows)}';rows.append(row)
            if row['eligible']:np.save(out/(row['label']+'.npy'),(base+np.array(row['coefficients'])@engine.basis).reshape(289,30))
            print('AFFINE8',json.dumps(row),flush=True)
        lib.write(out/'AFFINE_SEARCH.json',rows)
    # More flexible forecasts: retain changes agreed upon by three fitted priors.
    for weights in ((1,1,1,1,1),(1,1,1.5,1,1.5),(1,1,2,1,2)):
        acts=[action(base,q,values,scale,weights,.25) for q in qs]
        ds=np.stack(acts)-base
        same=(ds.min(0)>0)|(ds.max(0)<0)
        delta=np.where(same,np.sign(ds[0])*np.min(abs(ds),0),0.)
        for strength in (.25,.5,.75,1.):
            p=base+strength*delta;norm=np.array([abs(p-base).mean()/scale[0],np.sqrt(np.mean((p-base)**2))/scale[1]])
            risks=np.stack([lib.risks_numpy(p,q,values) for q in qs]);changes=100*(risks/scale-1);gains=-changes.mean(1)
            row=dict(kind='nonlinear',label=f'nonlinear8_{len(rows)}',objective_weights=list(weights),strength=strength,
                     eligible=bool(gains.min()>.2 and changes.max()<.5 and norm.max()<.08),expected_metrics=risks.tolist(),
                     model_changes_pct=changes.tolist(),worst_mean_gain_pct=float(gains.min()),
                     max_model_metric_regression_pct=float(changes.max()),prediction_change_norms=norm.tolist(),
                     rmse_is_estimated=True)
            np.save(out/(row['label']+'.npy'),p.reshape(289,30));rows.append(row)
            print('NONLINEAR8',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_mean_gain_pct'],default=None)
    selected_affine=max((r for r in rows if r['eligible'] and r['kind']=='affine'),key=lambda r:r['worst_mean_gain_pct'],default=None)
    report=dict(fits=fits,candidates=rows,selected=selected,selected_affine=selected_affine,gram_eigenvalues=eigen.tolist(),
                source_sha256=lib.sha(Path(__file__)),base_source_sha256=lib.sha(Path(lib.__file__)),
                backbone_training=False,gpu_calibration_models=len(qs),gpu_name=torch.cuda.get_device_name(),
                independent_validation=False,official_result=None,portal_action=False)
    for kind,row in [('PRIMARY',selected),('AFFINE_GUARDED',selected_affine)]:
        if row:
            p=np.load(out/(row['label']+'.npy'));assert np.isfinite(p).all() and (p>0).all()
            frame=frames[-1].copy();frame[frame.columns[1:]]=p
            path=out/f'CELL30_20261108_{kind}.csv';frame.to_csv(path,index=False,float_format='%.10f')
            np.testing.assert_allclose(pd.read_csv(path).iloc[:,1:],p,rtol=1e-14,atol=1e-8)
            report[kind.lower()+'_csv_sha256']=lib.sha(path)
    lib.write(out/'UPGRADE_EIGHT_REPORT.json',report)
    print('FINISHED8',json.dumps(dict(selected=selected,affine=selected_affine)),flush=True)
if __name__=='__main__':main()
