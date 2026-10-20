"""DEV-only first-order explanation of the frozen zero correction; not a new search."""
import numpy as np
from scipy.optimize import linprog
import core as c
from fit_fixed import Score

def main():
    c.guard();frozen=c.read(c.ROOT/'runs/frozen.json')
    reports=[]
    for method in c.METHODS:
        score=Score(method)
        _,jac=score.calc(np.zeros(2));mean=jac.mean(0)
        # Unit alpha movement and a calibration unit of .005 are only tangent coordinates.
        scaled=mean*np.array([1.,.005])
        tangent=[]
        for excluded in c.EXCLUDES:
            protected=[k for k in range(5) if k!=excluded]
            result=linprog(scaled.mean(0),A_ub=scaled[protected],b_ub=np.zeros(len(protected)),
                           bounds=[(0.,1.),(-1.,1.)],method='highs')
            assert result.success
            tangent.append(dict(excluded=excluded,minimum_directional_derivative=float(result.fun),
                                no_strict_mean_descent=bool(result.fun>=-1e-10),
                                tangent_coefficients=result.x.tolist()))
        reports.append(dict(method=method,metric_derivative_per_alpha=dict(zip(c.ev.KEYS,mean[:,0].tolist())),
            metric_derivative_per_unit_calibration=dict(zip(c.ev.KEYS,mean[:,1].tolist())),
            objective_derivative_per_alpha=float(mean[:,0].mean()),protected_tangent_checks=tangent))
    c.write(c.ROOT/'runs/diagnostics_development.json',dict(
        no_new_forecasts=True,no_new_candidate_or_weight_selection=True,no_CONF_read=True,
        purpose='Check analytic derivatives and feasible local descent at the frozen zero correction; lower derivative is better.',
        rows=reports,frozen_sha256=c.sha(c.ROOT/'runs/frozen.json'),source_sha256=c.sha(__file__)))
    print('HUBER_DIAGNOSTICS',[(x['method'],x['objective_derivative_per_alpha'],
          all(r['no_strict_mean_descent'] for r in x['protected_tangent_checks'])) for x in reports],flush=True)

if __name__=='__main__':main()
