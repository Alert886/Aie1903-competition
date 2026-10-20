"""DEV-only mechanism diagnostics after empty freeze; no extra candidate selection."""
import numpy as np
from scipy.optimize import linprog
import race_core as r
from fit import Score

def main():
    r.guard();assert r.read(r.ROOT/'runs/frozen.json')['selected']==[]
    diagnostics=[]
    for method in r.METHODS:
        score=Score(method);_,j=score.calc(np.zeros(2));grad=j.mean(0)
        expert={o:r.ev.load(r.ROOT/'runs/experts'/method/f'{o}.npy') for o in r.DEV}
        tangent=[]
        for excluded in r.EXCLUDES:
            protected=[i for i in range(5) if i!=excluded]
            # Unit-sized tangent box is diagnostic only, not a nonlinear fit.
            # Zero is feasible; a zero optimum rules out a first-order descent direction.
            opt=linprog(grad.mean(0),A_ub=grad[protected],b_ub=np.zeros(len(protected)),
                        bounds=[(0,1),(-1,1)],method='highs')
            assert opt.success
            tangent.append(dict(excluded=excluded,best_linearized_objective=float(opt.fun),direction=opt.x.tolist()))
        diagnostics.append(dict(method=method,native_expert=r.ev.evaluate(expert),
            zero_weight_metric_gradient=dict(zip(r.ev.KEYS,grad[:,0].tolist())),
            calibration_metric_gradient=dict(zip(r.ev.KEYS,grad[:,1].tolist())),
            mean_objective_direction_derivative=float(grad[:,0].mean()),
            protected_tangent_checks=tangent))
    r.write(r.ROOT/'runs/diagnostics_development.json',dict(methods=diagnostics,
        native_standalone_definition='Complete289-step q.5 after optional retrieval residual; compared with restored latest ensemble.',
        positive_derivative_means_error_increase=True,linear_programs_are_diagnostics_not_candidates=True,
        no_CONF_scores=True,no_new_selection=True))
    print('DIAGNOSTICS_SAVED',flush=True)

if __name__=='__main__':main()
