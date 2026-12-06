"""Larger convex public-feedback frontier with a preselected middle risk budget."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize

P=Path(__file__).resolve().parent;OLD=P.parent/'uniform_official_20261115';PREV=P.parent/'official_four_model_reweight_20261117'
NAMES=['Second','Clean7','Substantial','R65_weekend','Chronos2','T0beta','TimesFM','T0gamma']

def main():
    scores=json.loads((OLD/'inputs/official_reference.json').read_text())['scores']
    bank=dict(np.load(OLD/'inputs/scored_forecasts.npz'))
    expert=np.load(PREV/'inputs/four_expert_predictions.npz')
    for r in json.loads((PREV/'official_feedback.json').read_text())['records']:
        n=r['name'];scores[n]=r['scores'];bank[n]=expert[n+'_1728']
    ps=np.stack([bank[n] for n in NAMES]);s=np.array([scores[n] for n in NAMES])
    mse=s[:,1]**2;d2=np.mean((ps[:,None]-ps[None,:])**2,axis=(2,3));gram=(mse[:,None]+mse[None,:]-d2)/2
    assert np.linalg.eigvalsh(gram).min()>-1e5
    a=s[:,[0,2,3,4]].T/s[0,[0,2,3,4],None];norm=gram/mse[0]
    prior=np.array([.5,.5,0,0,0,0,0,0]);out=[];pred={}
    for budget in [.01,.02,.03]:
        def fun(w):
            return w@norm@w+.001*np.sum((w-prior)**2),2*norm@w+.002*(w-prior)
        r=minimize(fun,prior,jac=True,method='SLSQP',bounds=[(0,1),(0,1)]+[(0,.75)]*6,
                   constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(8)},
                                {'type':'ineq','fun':lambda w:1+budget-a@w,'jac':lambda w:-a},
                                {'type':'ineq','fun':lambda w:w[:2].sum()-.5,'jac':lambda w:np.r_[np.ones(2),np.zeros(6)]},
                                {'type':'ineq','fun':lambda w:.5-w[4:].sum(),'jac':lambda w:np.r_[np.zeros(4),-np.ones(4)]}],
                   options={'ftol':1e-13,'maxiter':350})
        assert r.success,r.message
        w=r.x;w[abs(w)<1e-11]=0;w/=w.sum()
        assert (a@w<=1+budget+1e-8).all() and w[:2].sum()>=.5-1e-8
        mixed=np.einsum('i,ihc->hc',w,ps);key=f'budget_{budget:.2f}'
        rmse=float(np.sqrt(w@gram@w));upper=w@s[:,[0,2,3,4]]
        # Conservative published-score rounding uncertainty under identical scorer/files.
        dmse=float(w@(2*s[:,1]*.00005+.00005**2))
        uncertainty=float(max(np.sqrt(w@gram@w+dmse)-rmse,rmse-np.sqrt(w@gram@w-dmse)))
        row={'id':key,'risk_budget_pct':100*budget,'weights':dict(zip(NAMES,w.tolist())),
             'official_rmse_from_identity_not_new_score':rmse,'rmse_gain_vs_second_pct':float(100*(1-rmse/s[0,1])),
             'rmse_gain_vs_previous_delivered_candidate_pct':float(100*(1-rmse/863666.36429495)),
             'score_rounding_only_rmse_uncertainty_abs':uncertainty,
             'four_loss_upper_bounds':dict(zip(['MAE','MAPE','masked_low','masked_high'],upper.tolist())),
             'four_upper_bound_regression_vs_second_pct':(100*(upper/s[0,[0,2,3,4]]-1)).tolist(),
             'mean_abs_change_vs_second':float(abs(mixed-ps[0]).mean()),
             'max_abs_change_vs_second':float(abs(mixed-ps[0]).max())}
        out.append(row);pred[key]=mixed
    selected=next(r for r in out if r['id']=='budget_0.02')
    result={'selected':selected,'candidates':out,'model_order':NAMES,'metric_order':['MAE','RMSE','MAPE','masked_low','masked_high'],
            'score_matrix':s.tolist(),'gram_min_eigenvalue':float(np.linalg.eigvalsh(gram).min()),
            'criterion':'Predeclared2%four-loss upper-bound budget. No assertion of measured four-loss regression/improvement.',
            'independent_performance_validation_passed':False,'all_five_metrics_improved_known':False,
            'official_mae_mape_point_estimates_available':False,
            'assumptions':'All scored source files unchanged, same target rows/columns/masks/evaluator; screenshots with(1) assumed unmodified copies.',
            'labels_used':False,'sunday_labels_used':False,'future_truth_gate':False,'per_cell_weights':False}
    (P/'convex_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(P/'convex_predictions.npz',**pred,selected=pred[selected['id']])
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
