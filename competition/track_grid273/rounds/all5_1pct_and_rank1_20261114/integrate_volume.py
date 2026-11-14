"""One final six-coefficient integration; no retuning after 1439 scoring."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from solve_native import score,Risk

P=Path(__file__).resolve().parent;CORE=np.array([0,1,3,4]);OS=[861,1150,1439,1728]

def main():
    y=pd.read_csv(P/'inputs/weekday_train.csv').iloc[:,1:].to_numpy(float)
    ta=np.load(P/'inputs/teammate_aligned.npz');anchor=np.load(P/'native_predictions.npz');new=np.load(P/'volume_predictions.npz')
    levels=new['levels'];mass=np.diff(np.r_[0,(levels[1:]+levels[:-1])/2,1]);banks={}
    plan={'anchor':'frozen native mixture','experts':['volume_q35','volume_q50','volume_native_mean'],
          'flow_gates_log10':[5,6],'gate_width':.2,'per_region_total_cap':.4,
          'expert_clip_relative_anchor':[.6,1.4],'fit':[861,1150],'all_five_fit_metrics_no_regression_vs_anchor':True,
          '1439_previously_exposed':True,'selection':'single SLSQP; reject unsuccessful/infeasible; do not select on 1439'}
    (P/'integration_plan.json').write_text(json.dumps(plan,indent=2))
    for o in OS:
        b=anchor[f'p_{o}'];q=new[f'q_volume_{o}']
        ix=lambda l:int(np.where(np.isclose(levels,l))[0][0])
        experts=np.stack([q[ix(.35)],q[ix(.5)],(q*mass[:,None,None]).sum(0)],-1)
        experts=np.clip(experts,.6*b[...,None],1.4*b[...,None])
        lb=np.log10(ta[f'{o}_GPU1']+1);s1=expit((lb-5)/.2);s2=expit((lb-6)/.2)
        gates=np.stack([s1-s2,s2],-1)
        d=(gates[...,None]*(experts-b[...,None])[...,None,:]).reshape(289,273,6)
        banks[o]=(b,d)
    truth=lambda o:y[o-290:o-290+289]
    rs=[Risk(truth(o),*banks[o]) for o in OS[:2]]
    yy=np.concatenate([truth(o) for o in OS[:2]]);bb=np.concatenate([banks[o][0] for o in OS[:2]]);dd=np.concatenate([banks[o][1] for o in OS[:2]])
    pool=Risk(yy,bb,dd);pool.baseline=score(yy,np.concatenate([ta[f'{o}_GPU1'] for o in OS[:2]]))
    official=np.array([127890.4981,553327.6034,512.4291,49.413,41.5171]);target=np.array([126106.791822,547794.327366,507.304809,43.532181,39.5216]);need=(1-target/official)[CORE]
    row=np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]])
    def obj(x):
        g,j=pool.value_grad(x[:6]);w=x[:6]
        return -x[-1]+.002*(w@w),np.r_[.004*w,-1]
    def con(x):
        w=x[:6];g,j=pool.value_grad(w)
        v=[g[CORE]-need*x[-1],.4-row@w];J=[np.column_stack([j[CORE],-need]),np.column_stack([-row,np.zeros(2)])]
        for r in rs:
            gr,jr=r.value_grad(w);v.append(gr);J.append(np.column_stack([jr,np.zeros(5)]))
        return np.concatenate(v),np.vstack(J)
    # Start from the known feasible anchor's actual progress, avoiding a degenerate t=0 corner.
    anchor_progress=float(np.min(pool.value_grad(np.zeros(6))[0][CORE]/need))
    start=np.r_[np.zeros(6),max(0,anchor_progress-1e-8)]
    res=minimize(obj,start,jac=True,method='SLSQP',bounds=[(0,.4)]*6+[(0,5)],constraints=[{'type':'ineq','fun':lambda x:con(x)[0],'jac':lambda x:con(x)[1]}],options={'ftol':1e-10,'maxiter':300})
    assert res.fun<=obj(start)[0]+1e-7, 'Solver worse than known feasible anchor'
    info={'success':bool(res.success),'message':str(res.message),'min_constraint':float(con(res.x)[0].min()),'weights':res.x[:6].tolist(),'progress_fit':float(res.x[-1]),'anchor_progress_fit':anchor_progress,'iterations':int(res.nit)}
    (P/'integration_frozen.json').write_text(json.dumps(info,indent=2));print('SOLVER',info,flush=True)
    if not res.success or info['min_constraint']< -1e-7:raise RuntimeError('integration rejected')
    pred={o:np.maximum(banks[o][0]+banks[o][1]@res.x[:6],0) for o in OS}
    result={'solver':info,'windows':{},'qualified':False,'metrics_order':['MAE','RMSE','MAPE','masked_1e4','masked_1e5']}
    for o in OS[:-1]:
        m=score(truth(o),pred[o]);gp=score(truth(o),ta[f'{o}_GPU1']);old=score(truth(o),anchor[f'p_{o}'])
        result['windows'][str(o)]={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/gp)).tolist(),'gain_native_pct':(100*(1-m/old)).tolist()}
    yy=np.concatenate([truth(o) for o in OS[:-1]]);pp=np.concatenate([pred[o] for o in OS[:-1]]);bb=np.concatenate([ta[f'{o}_GPU1'] for o in OS[:-1]])
    m=score(yy,pp);b=score(yy,bb);result['pooled']={'metrics':m.tolist(),'gain_gpu1_pct':(100*(1-m/b)).tolist()};result['heuristic_official_estimate_not_score']=(official*m/b).tolist()
    np.savez_compressed(P/'integration_predictions.npz',**{f'p_{o}':p for o,p in pred.items()})
    (P/'integration_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
