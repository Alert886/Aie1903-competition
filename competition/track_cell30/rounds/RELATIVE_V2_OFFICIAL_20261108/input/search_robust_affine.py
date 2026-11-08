"""Minimax affine optimization under seven fitted support/prior assumptions."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
import upgrade_scores as lib
from upgrade_eight import Risk

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    out=root/'robust_affine';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text())
    frames=[pd.read_csv(root/'inputs'/r['filename']) for r in records]
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records])
    scale=scores[-1];base=preds[-1];k=len(preds)-1
    supports=[np.load(root/'inputs/synthetic_support.npy',allow_pickle=False)]
    supports.extend(np.load(root/f'stress/width_{width}/support.npy',allow_pickle=False) for width in (.8,1.25))
    values=np.concatenate(supports,axis=1);qs=[];labels=[]
    for group,(folder,shares) in enumerate(((root/'results8',(.35,.5,.75)),(root/'stress/width_0.8',(.35,.75)),(root/'stress/width_1.25',(.35,.75)))):
        for share in shares:
            with np.load(folder/f'posterior_{share}.npz',allow_pickle=False) as z:q=z['probabilities']
            padded=np.zeros(values.shape);padded[:,group*43:(group+1)*43]=q
            qs.append(padded);labels.append(f'{group}_{share}')
    engine=Risk(qs,values,preds,scores)
    old=json.loads((root/'results8/UPGRADE_EIGHT_REPORT.json').read_text())['selected_affine']['coefficients']
    rows=[]
    for budget,trust,cap in ((.08,.35,.997),(.08,.50,.997),(.12,.50,.997),(.12,.50,.99),(.12,.75,.997),(.12,.75,.99)):
        for weight in ((1,1,1,1,1),(1,1,1.5,1,1.5)):
            weights=np.array(weight,dtype=float);weights/=weights.sum()
            def objective(x):
                risk,jac,_,_=engine.eval(x);v=(risk/scale*weights).sum(1);ix=np.argmax(v)
                return v[ix]+.000005*(x@x),(jac[ix]/scale[:,None]*weights[:,None]).sum(0)+.00001*x
            def con(x):
                risk,_,p,interval=engine.eval(x);d=p-base
                return np.r_[(1.0005-risk/scale).ravel(),cap-interval[1]/scale[1],trust-np.max(abs(d)/base),
                             budget-abs(d).mean()/scale[0],budget-np.sqrt(np.mean(d*d))/scale[1]]
            r=minimize(objective,np.array(old),jac=True,method='SLSQP',bounds=[(-5.,5.)]*k,
                       constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=180,ftol=1e-10))
            risk,_,p,interval=engine.eval(r.x);changes=100*(risk/scale-1);gains=-changes.mean(1)
            row=dict(label=f'robust_affine_{len(rows)}',kind='affine',budget=budget,trust=trust,cap=cap,weights=list(weight),
                     eligible=bool(con(r.x).min()>-2e-7 and gains.min()>.3),coefficients=r.x.tolist(),
                     affine_weights=np.r_[r.x,1-r.x.sum()].tolist(),expected_metrics=risk.tolist(),
                     model_changes_pct=changes.tolist(),worst_mean_gain_pct=float(gains.min()),rmse_interval=interval,
                     constraint_min=float(con(r.x).min()),solver_success=bool(r.success),
                     mean_absolute_change=float(abs(p-base).mean()),rms_change=float(np.sqrt(np.mean((p-base)**2))))
            np.save(out/(row['label']+'.npy'),p.reshape(289,30));rows.append(row)
            lib.write(out/'ROBUST_AFFINE_REPORT.json',dict(candidates=rows,selected=None,model_labels=labels,official_result=None,independent_validation=False))
            print('ROBUST_AFFINE',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_mean_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));assert np.isfinite(p).all() and (p>0).all()
        frame=frames[-1].copy();frame[frame.columns[1:]]=p
        path=out/'CELL30_20261108_ROBUST_V2.csv';frame.to_csv(path,index=False,float_format='%.10f')
        np.testing.assert_allclose(pd.read_csv(path).iloc[:,1:],p,rtol=1e-14,atol=1e-8)
        selected['csv_sha256']=lib.sha(path)
    lib.write(out/'ROBUST_AFFINE_REPORT.json',dict(candidates=rows,selected=selected,model_labels=labels,
              official_result=None,independent_validation=False,source_sha256=lib.sha(Path(__file__))))
    print('FINISHED_ROBUST',json.dumps(selected),flush=True)
if __name__=='__main__':main()
