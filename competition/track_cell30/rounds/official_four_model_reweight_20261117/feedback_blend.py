"""Bounded public-feedback stacking, no target labels loaded by this stage."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize

P=Path(__file__).resolve().parent
OLD=P.parent/'uniform_official_20261115'
NAMES=['Second','Clean7','Substantial','R65_weekend','Chronos2','T0beta','TimesFM','T0gamma']

def main():
    refs=json.loads((OLD/'inputs/official_reference.json').read_text())
    bank=dict(np.load(OLD/'inputs/scored_forecasts.npz'))
    feedback=json.loads((P/'official_feedback.json').read_text())
    expert=np.load(P/'inputs/four_expert_predictions.npz')
    scores=dict(refs['scores'])
    for r in feedback['records']:
        scores[r['name']]=r['scores'];bank[r['name']]=expert[r['name']+'_1728']
    ps=np.stack([bank[n] for n in NAMES]);s=np.array([scores[n] for n in NAMES])
    assert ps.shape==(8,289,30) and np.isfinite(ps).all() and (ps>=0).all()
    d2=np.mean((ps[:,None]-ps[None,:])**2,axis=(2,3))
    mse=s[:,1]**2
    gram=(mse[:,None]+mse[None,:]-d2)/2
    eig=np.linalg.eigvalsh(gram)
    assert eig.min()>=-1e5, eig
    norm=gram/mse[0]
    l1ix=[0,2,3,4];a=s[:,l1ix].T/s[0,l1ix,None]
    prior=np.eye(8)[0]
    out=[]
    predictions={}
    for budget in [0.,.001,.005]:
        def fun(w):
            delta=w-prior
            return w@norm@w+.001*(delta@delta),2*norm@w+.002*delta
        res=minimize(fun,prior,method='SLSQP',jac=True,bounds=[(.5,1)]+[(0,.5)]*3+[(0,.15)]*4,
                     constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(8)},
                                  {'type':'ineq','fun':lambda w:1+budget-a@w,'jac':lambda w:-a},
                                  {'type':'ineq','fun':lambda w:.15-w[4:].sum(),'jac':lambda w:np.r_[np.zeros(4),-np.ones(4)]}],
                     options={'ftol':1e-13,'maxiter':400})
        w=res.x;w[abs(w)<1e-12]=0;w/=w.sum()
        assert res.success and (a@w<=1+budget+1e-8).all() and w[4:].sum()<=.15+1e-8
        p=np.einsum('i,ihc->hc',w,ps)
        rmse=float(np.sqrt(w@gram@w))
        upper=w@s[:,l1ix]
        key=f'budget_{budget:.3f}'
        predictions[key]=p
        row={'id':key,'budget_pct':100*budget,'weights':dict(zip(NAMES,w.tolist())),
             'rmse_from_aggregate_identity':rmse,'rmse_gain_vs_second_pct':float(100*(1-rmse/s[0,1])),
             'four_loss_upper_bounds':dict(zip(['MAE','MAPE','Masked_MAPE_300k','Masked_MAPE_1m'],upper.tolist())),
             'four_upper_bound_change_vs_second_pct':(100*(upper/s[0,l1ix]-1)).tolist(),
             'mean_abs_prediction_change_vs_second':float(np.mean(abs(p-ps[0]))),
             'success':bool(res.success)}
        out.append(row)
    eligible=[r for r in out if r['mean_abs_prediction_change_vs_second']>1e-5 and r['rmse_gain_vs_second_pct']>1e-5]
    assert eligible,'No distinct admissible candidate'
    selected=eligible[0]
    # Freeze and save before any further diagnostic, not a blind validation claim.
    report={'names':NAMES,'scored_metrics':s.tolist(),'metric_order':['MAE','RMSE','MAPE','masked_low','masked_high'],
            'gram_min_eigenvalue':float(eig.min()),'candidates':out,'selected':selected,
            'status':'research_candidate_feedback_informed_not_officially_scored',
            'rmse_assumptions':'Same forecast files, hidden targets, rows and squared-error evaluator. Scores rounded to4decimals. Uploaded (1) filenames are assumed unmodified copies.',
            'four_loss_note':'Upper bounds, not point estimates. Valid for convex combinations under identical labels, masks and evaluation denominators.',
            'five_metrics_all_improved':False,'new_sunday_labels_read':False}
    (P/'feedback_blend_results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    np.savez_compressed(P/'feedback_blend_predictions.npz',**predictions,selected=predictions[selected['id']])
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
