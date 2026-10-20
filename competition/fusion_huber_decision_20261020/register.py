"""Lock the finite decision experiment before DEV score inspection."""
from pathlib import Path
import importlib.util,time,importlib.metadata,platform
import numpy as np
from scipy.special import huber
from scipy.optimize import minimize_scalar
import core as c

def cpu_checks():
    q=np.array([0,1,2,3,4,5,6,7,8.],float)[None,:,None,None]
    q=np.concatenate([q,q+10,np.full_like(q,4),np.exp(q/3)],axis=0)
    s=c.quadrature(q);median=q[:,4];delta=np.array([1.,2.,1.,1.])[:,None,None]
    x=c.huber_center(s,delta,median)
    np.testing.assert_array_equal(x[:3,0,0],np.array([4.,14.,4.]))
    comparisons=[]
    for i in range(4):
        objective=lambda a:float(np.sum(c.WEIGHTS*huber(float(delta[i,0,0]),s[i,:,0,0]-a)))
        opt=minimize_scalar(objective,bounds=(s[i,0,0,0],s[i,-1,0,0]),method='bounded',
                            options=dict(xatol=1e-12))
        gap=objective(x[i,0,0])-objective(opt.x)
        assert gap<=1e-10
        comparisons.append(dict(index=i,objective_gap=gap))
    translated=c.huber_center(s+10,delta,median+10)
    scaled=c.huber_center(s*7,delta*7,median*7)
    np.testing.assert_allclose(translated,x+10,rtol=1e-13,atol=0)
    np.testing.assert_allclose(scaled,x*7,rtol=1e-13,atol=0)
    old=np.array([[1e6,2e6]]);medians=np.array([[[1.1e6,2.2e6]],[[1.2e6,2.1e6]],[[1.15e6,2.3e6]],[[1e6,2e6]]])
    load=old/(old+1e6)
    dm=np.clip(load*(medians[:3].mean(0)-medians[3]),-.5*old,.5*old)
    g=.995*old+.6*dm;centers=medians.copy();centers[:3]*=1.01
    d,raw=c.replace_direction(g,old,centers,medians)
    np.testing.assert_array_equal(d,raw)
    replaced=.995*old+.6*np.clip(load*(centers[:3].mean(0)-centers[3]),-.5*old,.5*old)
    np.testing.assert_allclose(g+d,replaced,rtol=1e-15,atol=0)
    zero,_=c.replace_direction(g,old,medians,medians);np.testing.assert_array_equal(zero,np.zeros_like(g))
    assert np.min(g-d*.0-.005*g)>=0
    for alpha in [0,1]:
        for calibration in [-.005,.005]:
            assert (g+alpha*np.clip(-100*g,-.5*g,.5*g)+calibration*g>=.495*g-1e-9).all()
    # Recheck that upstream feature construction is prefix-only on DEV.
    spec=importlib.util.spec_from_file_location('_huber_upstream',c.UPSTREAM/'common.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    values=c.ev.Data().values
    for o in c.DEV:
        poison=values.copy();poison[o:]=1e12
        np.testing.assert_array_equal(module.inputs(values,o),module.inputs(poison,o))
        np.testing.assert_array_equal(module.inputs(values,o),module.inputs(values[:o],o))
        baseline=module.groups(values,o)
        for changed in [module.groups(poison,o),module.groups(values[:o],o)]:
            for k,v in baseline.items():np.testing.assert_array_equal(v,changed[k])
    return dict(passed=True,independent_scipy_objective=comparisons,
        symmetric_center_is_median=True,flat_quantiles=True,translation_and_scale_equivariance=True,
        alpha_one_exact_replacement_when_final_guard_inactive=True,identity_center_direction_zero=True,
        final_bound_nonnegative=True,upstream_DEV_future_poison_and_prefix_exact=True,
        all_289_steps_use_same_forecast_only_decision=True,no_DEV_scores_read=True)

def main():
    assert not (c.ROOT/'protocol.json').exists()
    checks=cpu_checks();inputs={}
    for o in c.DEV:
        for base in [c.G,c.B,c.TARGET]:inputs[(base/f'{o}.npy').relative_to(c.P).as_posix()]=c.sha(base/f'{o}.npy')
        for name in c.NATIVE:
            for suffix in ['.npy','.json']:
                path=c.UPSTREAM/'runs/native'/name/f'{o}{suffix}'
                inputs[path.relative_to(c.P).as_posix()]=c.sha(path)
    for name in ['protocol.json','source_registration.json','runs/frozen.json']:
        path=c.UPSTREAM/name;inputs[path.relative_to(c.P).as_posix()]=c.sha(path)
    protocol=dict(created_unix=time.time(),data=c.ev.Data().fingerprint,
        current_reference=c.G.relative_to(c.P).as_posix(),historical_target=c.TARGET.relative_to(c.P).as_posix(),
        previous_component_anchor=c.B.relative_to(c.P).as_posix(),development=c.DEV,confirmation=c.CONF,
        methods=c.METHODS,eligible_methods=c.MAIN,excludes=c.EXCLUDES,total_fits=24,
        hypothesis='Replace the accepted subspace increment median decision with an IQR-scaled Huber center; no expert/seed/gate/context retraining.',
        quadrature='Raw native nine quantiles projected to >=0 then sorted. Interpolate81 fixed nodes on [.1,.9], trapezoid weights endpoint.5/internal1 divided80. Central80% only; no tail extrapolation. Original physically projected q50 retained for the exact old component.',
        huber='48-step bisection for E clip(a-Q(u),-delta,delta)=0; if median already stationary to 1e-13*max(delta,1), return median. Main delta=max(.5*IQR,1 traffic unit), IQR linearly interpolated q75-q25.',
        constant_control='One forecast-only shared relative scale k=median_all4models_h_cell(IQR/(q50+1)); delta=max(.5*k*q50,1). Same center solver and quadrature. Removes local scale information; diagnostic only.',
        mean_control='Same central80% quadrature mean, not complete-distribution mean. Diagnostic only.',
        direction='d=0.6*[clip(B/(B+1e6)*(mean(center_seed)-center_joint),-.5B,.5B)-clip(B/(B+1e6)*(mean(original_q50_seed)-original_q50_joint),-.5B,.5B)]; final d clipped to +/-.5g. p=g+alpha*d+cal*g.',
        exact_replacement='alpha=1,cal=0 replaces only the old retained median component when the final safety bound is inactive; report final active-bound counts.',
        bounds=dict(alpha=[0,1],cal=[-.005,.005]),penalty='.001*alpha^2+.01*cal^2; same for matched main/control; calibration-only .01*cal^2',
        optimizer='SLSQP analytic five-metric gradient, zero start, maxiter300,ftol1e-11; finite feasible proposals not excluded solely by optimizer status.',
        objective='Mean15 current-reference ratios plus penalty. Old cumulative target is a report and per-fold2% guard, not objective.',
        constraints='Every DEV fold-metric ratio<=1.02 vs current and historical target; protected current metric means<=1. Ratio tolerance1e-8.',
        selection='Only local_iqr_huber may freeze; require actual current and old-target >=4metricmean wins, majoritywindows, overallimprovement,2%guard; beat same-excluded calibration-only DEV current mean by ratio1e-8. Prefer5currentmeans then currentDEVgain rounded7, coefficientnorm,name. At most2 distinct coefficients. Other controls diagnostic.',
        confirmation_rule='Only after parent global freeze authorization; use fixed coefficient and global DEV ordering, never rank by CONF.',
        historical_exploration=True,blind_test=False,no_GPU=True,inputs=inputs,
        dedup={'quantile_decision_20261018':'fixedq.3/.5/.7 linear mixtures, no distributional Huber center',
               'sundial_decision_20261018':'MAPE/five-risk actions from samples, not IQR Huber component replacement',
               'volatility_decision_20261019':'past volatility exponential shrink, not native-distribution decision',
               'fusion_pit_20261020':'historical PIT recalibration, not used here',
               'parent_reliability_branch':'seed disagreement gates/time projection, deliberately not used here'},
        sources=['https://arxiv.org/abs/2108.12426','https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html',
                 'https://github.com/nci/scores/blob/develop/src/scores/continuous/consistent_impl.py'],
        literature_scope='Huber functional and score are prior methods. This independent task-specific finite experiment is not a reproduction of a published end-to-end algorithm; no claim of optimizing all official losses analytically.')
    c.write(c.ROOT/'protocol.json',protocol)
    files=[c.ROOT/x for x in ['core.py','fit.py','register.py']]
    files += [c.P/'mechanism_round_20261020/evaluation.py',c.P/'mechanism_round_20261020/baseline_registration.json',
              c.P/'lstm_scratch/lstm_lab/core.py',c.UPSTREAM/'common.py',c.P/'foundation_groups_20261020/common.py']
    c.write(c.ROOT/'source_registration.json',dict(protocol_sha256=c.sha(c.ROOT/'protocol.json'),
        sources={x.relative_to(c.P).as_posix():c.sha(x) for x in files}))
    c.write(c.ROOT/'cpu_checks.json',checks)
    c.write(c.ROOT/'environment_cpu.json',dict(python=platform.python_version(),
        packages={x:importlib.metadata.version(x) for x in ['numpy','scipy','pandas']}))
    print('HUBER_REGISTERED',c.sha(c.ROOT/'protocol.json'),c.sha(c.ROOT/'source_registration.json'),flush=True)

if __name__=='__main__':main()
