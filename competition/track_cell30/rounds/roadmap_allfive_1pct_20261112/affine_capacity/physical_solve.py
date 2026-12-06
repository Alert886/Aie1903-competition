import json
from pathlib import Path
import numpy as np
import cvxpy as cp
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    output=HERE/'physical_results.json'
    if output.exists():raise FileExistsError(output)
    with np.load(HERE/'physical_inputs.npz',allow_pickle=False) as bank:p,second,r,base=bank['p'],bank['second'],bank['r'],int(bank['base'])
    ids=[i for i in range(len(p)) if i!=base];d=p[ids]-p[base];gram=d@d.T/d.shape[1];cross=.5*(r[ids]**2-r[base]**2-np.diag(gram))
    beta=cp.Variable(len(ids));w=cp.hstack([1-cp.sum(beta) if i==base else beta[ids.index(i)] for i in range(len(p))])
    ratio=d.T/second[:,None];offset=(p[base]-second)/second
    problem=cp.Problem(cp.Minimize(r[base]**2/1e12+2*(cross/1e12)@beta+cp.quad_form(beta,cp.psd_wrap(gram/1e12))),
        [ratio@beta+offset<=.15,ratio@beta+offset>=-.15,w<=8,w>=-8,cp.norm1(w)<=20])
    problem.solve(solver=cp.CLARABEL,warm_start=False,canon_backend='SCIPY',verbose=False,max_iter=200,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
    if beta.value is None:raise RuntimeError(str(problem.status))
    v=np.asarray(w.value).ravel();q=v@p;dist=np.mean((p[:,None]-p[None,:])**2,axis=-1);c=.5*v@dist@v
    lo=np.where(v>=0,r-.00005,r+.00005);hi=np.where(v>=0,r+.00005,r-.00005);interval=np.sqrt(np.maximum([v@(lo*lo)-c,v@(hi*hi)-c],0))
    excess=max(float(np.max(abs(q-second)/second)-.15),float(abs(v).sum()-20),float(abs(v).max()-8),abs(float(v.sum())-1),0.)
    result={'status':str(problem.status),'strict_solver_and_feasibility_pass':bool(problem.status==cp.OPTIMAL and excess<=1e-8),
        'weights':v.tolist(),'L1':float(abs(v).sum()),'max_point_relative_change':float(np.max(abs(q-second)/second)),
        'actual_max_violation':excess,'fixed_returned_weights_rmse_rounding_interval':interval.tolist(),
        'meets_RMSE_target_only':bool(interval[1]<=845146.2136),'other_four_metrics_known':False,'forecast_CSV_created':False,'official_submission':False}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='weights'},ensure_ascii=False))
