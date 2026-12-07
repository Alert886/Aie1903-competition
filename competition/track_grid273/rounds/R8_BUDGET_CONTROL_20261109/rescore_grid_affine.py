"""Correct fractional-support denominators and check scored endpoints before search."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from grid_score_calibration import Risk,sha,write,metric
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root;out=root/'affine_corrected';out.mkdir(exist_ok=True);torch.set_num_threads(4)
    records=json.loads((root/'inputs/scored_files.json').read_text());frames=[pd.read_csv(root/'inputs'/r['filename']) for r in records]
    preds=np.stack([f.iloc[:,1:].to_numpy(float).ravel() for f in frames]);scores=np.array([r['metrics'] for r in records]);base=preds[-1];scale=scores[0]
    values=np.load(root/'results/support.npy');qs=[]
    for name in ('balanced','sunday','native'):
        with np.load(root/f'results/posterior_{name}.npz') as z:qs.append(z['probabilities'])
    engine=Risk(values,qs,preds,scores);k=len(preds)-1;errors=[]
    for i in range(len(preds)):
        theta=np.zeros(k)
        if i<k:theta[i]=1
        actual=engine.eval(theta)[0]
        direct=np.stack([metric(preds[i],q,values) for q in qs]);direct[:,1]=scores[i,1]
        np.testing.assert_allclose(actual,direct,rtol=1e-10,atol=1e-5)
        errors.append(float(abs(actual/scores[i]-1).max()*100))
    assert max(errors)<.1
    theta=np.array([.014,-.031,.027,-.018,.013,-.009,.006]);_,jac,_,_=engine.eval(theta);derivative_errors=[]
    for j in (0,4,6):
        h=1e-6;d=np.eye(k)[j]*h;num=(engine.eval(theta+d)[0]-engine.eval(theta-d)[0])/(2*h)
        derivative_errors.append(float(np.max(abs(num-jac[:,:,j])/np.maximum(scores[-1],1))))
    assert max(derivative_errors)<1e-4,derivative_errors
    write(out/'RISK_CORRECTNESS_CHECK.json',dict(scored_endpoint_max_error_pct=errors,max_scaled_jacobian_error=max(derivative_errors),
          fractional_positive_support_count=int(np.sum((values>0)&(values<1))),fractional_values_use_exact_reciprocal=True,passed=True))
    rows=[]
    for cap,budget,allow in ((.999,.08,.005),(.995,.12,.01),(.99,.18,.02)):
        for objective_scale in (scale,scores[-1]):
            def objective(x):
                risk,jac,_,_=engine.eval(x);value=(risk/objective_scale).mean(1);ix=np.argmax(value)
                return value[ix]+.000003*(x@x),(jac[ix]/objective_scale[:,None]).mean(0)+.000006*x
            def con(x):
                risk,_,p,interval=engine.eval(x);delta=p-base;guard=scores[-1]*(1+allow);guard[2]=scores[-1,2]*.98
                return np.r_[((guard-risk)/scores[-1]).ravel(),cap-interval[1]/scores[-1,1],np.min(p/np.maximum(base,1))-.001,
                             budget-abs(delta).mean()/scores[-1,0],budget-np.sqrt(np.mean(delta*delta))/scores[-1,1]]
            solutions=[]
            for start in (np.zeros(k),np.eye(k)[0]*.1):
                r=minimize(objective,start,jac=True,method='SLSQP',bounds=[(-4.,4.)]*k,constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=200,ftol=1e-11))
                if con(r.x).min()>-2e-7:solutions.append((objective(r.x)[0],r))
            row=dict(label=f'corrected_affine_{len(rows)}',cap=cap,budget=budget,allow=allow,objective_scale=objective_scale.tolist(),eligible=False)
            if solutions:
                _,r=min(solutions,key=lambda v:v[0]);risk,_,p,interval=engine.eval(r.x)
                gains=100*(1-(risk/scale).mean(1)/np.mean(scores[-1]/scale))
                row.update(eligible=bool(gains.min()>.2),affine_weights=np.r_[r.x,1-r.x.sum()].tolist(),coefficients=r.x.tolist(),
                           expected_metrics=risk.tolist(),changes_pct_vs_v5=(100*(risk/scores[-1]-1)).tolist(),
                           fixed_r70_composite_gain_pct=gains.tolist(),worst_r70_gain_pct=float(gains.min()),rmse_interval=interval,
                           constraint_min=float(con(r.x).min()))
                np.save(out/(row['label']+'.npy'),p.reshape(289,273))
            rows.append(row);write(out/'SEARCH_PROGRESS.json',rows);print('CORRECTED_AFFINE',json.dumps(row),flush=True)
    selected=max((r for r in rows if r['eligible']),key=lambda r:r['worst_r70_gain_pct'],default=None)
    if selected:
        p=np.load(out/(selected['label']+'.npy'));frame=frames[-1].copy();frame[frame.columns[1:]]=p;csv=out/'grid273_SCORE_CALIBRATED_V7_CORRECTED.csv'
        frame.to_csv(csv,index=False,float_format='%.10f');selected['candidate_sha256']=sha(csv)
    write(out/'GRID_REPORT.json',dict(candidates=rows,selected=selected,source_sha256=sha(Path(__file__)),
          corrected_risk_source_sha256=sha(Path(__file__).parent/'grid_score_calibration.py'),
          original_calibration_parameters_reused=True,scored_endpoint_error_pct=errors,official_result=None,independent_validation=False))
    print('CORRECTED_AFFINE_COMPLETE',json.dumps(selected),flush=True)
if __name__=='__main__':main()
